###############################################################################
#  riccati_pas_coop_soa.jl
#
#  Cooperative SoA scan — single launch, Nx threads per element.
#
#  Why the previous kernels are slow
#  ------------------------------------
#  riccati_pas_cooperative.jl:  1 thread/element → n=101 ⟹ 4 warps (6% occupancy).
#    GPU cannot hide memory latency with only 4 warps; SM stalls waiting for
#    every global-memory load.
#
#  riccati_pas_cublas.jl:  Nx threads/element (better occupancy) but fires
#    ~49 separate kernel/cuBLAS dispatches per solve — dominates the time.
#
#  This kernel combines both fixes:
#    1. Nx threads per element  →  n*Nx = 101*8 = 808 threads (25 warps, ~40%
#       occupancy) so the SM can hide most memory latency.
#    2. Single cooperative launch  →  all log₂(N) Hillis-Steele passes run
#       inside ONE kernel, separated by CUDA.CG.sync(grid).
#    3. SoA global layout (reuses CuBLASWorkspace) + load working matrices
#       into SMEM per block  →  coalesced reads, no redundant loads.
#    4. Matrix products computed inline (no cuBLAS dispatch overhead).
#
#  Shared-memory layout per block  (T-elements, 1-indexed, col-major matrices):
#    [1          .. 2Nx²]         augA  [Nx, 2Nx]  — augmented system for Kr
#    [2Nx²+1     .. 4Nx²]         augB  [Nx, 2Nx]  — augmented system for Kl
#    [4Nx²+1     .. 5Nx²]         sC   = l.C   (loaded from SoA global)
#    [5Nx²+1     .. 6Nx²]         sA_r = r.A
#    [6Nx²+1     .. 7Nx²]         sP   = r.P
#    [7Nx²+1     .. 8Nx²]         sA_l = l.A
#    [8Nx²+1     .. 9Nx²]         C_tmp (C_new before symmetrisation)
#    [9Nx²+1     .. 10Nx²]        P_tmp
#    [10Nx²+1    .. 10Nx²+Nx]     v_c
#    [10Nx²+Nx+1 .. 10Nx²+2Nx]   v_p
#
#  Total SMEM per block: (10 Nx² + 2 Nx) × sizeof(T)
#    Nx= 8: 5.2 KB  ✓    Nx=16: 20.7 KB  ✓    Nx=22: 39.4 KB  ✓
#
#  Usage (drop-in for tvlqt_cublas!):
#      include("riccati_pas_cublas.jl")
#      include("riccati_pas_coop_soa.jl")
#
#      ws = build_cublas_workspace(Nx, Nu, Float64, Thorizon)
#      Ps, ps = tvlqt_coop_soa!(ws, Q, q, R, r, M, A, B, c)
###############################################################################

if !@isdefined(CuBLASWorkspace)
    include(joinpath(@__DIR__, "riccati_pas_cublas.jl"))
end

const _CS_HAS_CUDA = try
    @eval using CUDA
    CUDA.functional()
catch
    false
end

if _CS_HAS_CUDA

###############################################################################
#  Cooperative SoA kernel
#  Grid : (n,)  — one block per scan element
#  Block: (Nx,) — one thread per matrix column
###############################################################################

function _coop_soa_kernel!(
    # Two SoA ping-pong buffers (buffer A = initial leaves, buffer B = scratch)
    bA_A::CuDeviceArray{T,3}, bA_c::CuDeviceMatrix{T},
    bA_C::CuDeviceArray{T,3}, bA_p::CuDeviceMatrix{T},
    bA_P::CuDeviceArray{T,3},
    bB_A::CuDeviceArray{T,3}, bB_c::CuDeviceMatrix{T},
    bB_C::CuDeviceArray{T,3}, bB_p::CuDeviceMatrix{T},
    bB_P::CuDeviceArray{T,3},
    n::Int, Nx::Int,
) where {T}

    grid = CUDA.CG.this_grid()
    b  = blockIdx().x    # element index, 1..n
    j  = threadIdx().x   # column index,  1..Nx
    Nx2 = 2 * Nx

    shmem = @cuDynamicSharedMem(T, 10 * Nx * Nx + 2 * Nx)

    # SMEM offsets (all 1-indexed)
    O_augA = 0             # augA[Nx, 2Nx]  col-major
    O_augB = 2 * Nx * Nx  # augB[Nx, 2Nx]
    O_sC   = 4 * Nx * Nx  # l.C
    O_sAr  = 5 * Nx * Nx  # r.A
    O_sP   = 6 * Nx * Nx  # r.P
    O_sAl  = 7 * Nx * Nx  # l.A
    O_Ctmp = 8 * Nx * Nx  # C_new (before symm)
    O_Ptmp = 9 * Nx * Nx  # P_new (before symm)
    O_vc   = 10 * Nx * Nx          # v_c[Nx]
    O_vp   = 10 * Nx * Nx + Nx     # v_p[Nx]

    # Helper: column-major index in [Nx, Nx] sub-matrix
    # M[i, col] is at offset + (col-1)*Nx + i  (1-indexed)
    @inline cm(off, i, col) = off + (col - 1) * Nx + i

    # Ping-pong: src starts as buffer A (leaves), dst as buffer B
    src_A = bA_A; src_c = bA_c; src_C = bA_C; src_p = bA_p; src_P = bA_P
    dst_A = bB_A; dst_c = bB_c; dst_C = bB_C; dst_p = bB_p; dst_P = bB_P

    d = 1
    while d < n

        bl = b        # left  operand slot (1..n)
        br = b - d    # right operand slot (1..n-d); only valid when b > d

        # ---- COPY pass (b ≤ d: no combination, just propagate) ---------------
        if b <= d
            @inbounds for i in 1:Nx
                dst_A[i, j, bl] = src_A[i, j, bl]
                dst_C[i, j, bl] = src_C[i, j, bl]
                dst_P[i, j, bl] = src_P[i, j, bl]
            end
            if j == 1
                @inbounds for i in 1:Nx
                    dst_c[i, bl] = src_c[i, bl]
                    dst_p[i, bl] = src_p[i, bl]
                end
            end
            CUDA.CG.sync(grid)
            src_A, dst_A = dst_A, src_A
            src_c, dst_c = dst_c, src_c
            src_C, dst_C = dst_C, src_C
            src_p, dst_p = dst_p, src_p
            src_P, dst_P = dst_P, src_P
            d <<= 1
            continue
        end

        # ---- COMBINE pass: dst[bl] = src[bl] ⊕ src[br] ----------------------
        # l = src[bl]  (earlier time),  r = src[br]  (later time)

        # --- Load 4 Nx×Nx matrices into SMEM (thread j fills column j) -------
        @inbounds for i in 1:Nx
            shmem[cm(O_sC,  i, j)] = src_C[i, j, bl]   # l.C
            shmem[cm(O_sAr, i, j)] = src_A[i, j, br]   # r.A
            shmem[cm(O_sP,  i, j)] = src_P[i, j, br]   # r.P
            shmem[cm(O_sAl, i, j)] = src_A[i, j, bl]   # l.A
        end
        sync_threads()

        # --- Fill augmented systems -------------------------------------------
        # augA = [Mr^T | r.A^T]:   Mr = I + l.C * r.P
        # Mr^T[i, j] = Mr[j, i] = delta(i,j) + (l.C * r.P)[j, i]
        @inbounds for i in 1:Nx
            sv = zero(T)
            for kk in 1:Nx
                sv += shmem[cm(O_sC, j, kk)] * shmem[cm(O_sP, kk, i)]
            end
            shmem[O_augA + (i-1)*Nx2 + j]       = sv + (i == j ? one(T) : zero(T))
            shmem[O_augA + (i-1)*Nx2 + Nx + j]  = shmem[cm(O_sAr, j, i)]  # r.A^T[i,j]=r.A[j,i]
        end
        # augB = [Ml^T | l.A]:   Ml = I + r.P * l.C
        # Ml^T[i, j] = Ml[j, i] = delta(i,j) + (r.P * l.C)[j, i]
        @inbounds for i in 1:Nx
            sv = zero(T)
            for kk in 1:Nx
                sv += shmem[cm(O_sP, j, kk)] * shmem[cm(O_sC, kk, i)]
            end
            shmem[O_augB + (i-1)*Nx2 + j]       = sv + (i == j ? one(T) : zero(T))
            shmem[O_augB + (i-1)*Nx2 + Nx + j]  = shmem[cm(O_sAl, i, j)]  # l.A[i,j]
        end
        sync_threads()

        # --- Forward elimination (thread 1 drives, others wait) ---------------
        if j == 1
            @inbounds for col in 1:Nx
                ip = inv(shmem[O_augA + (col-1)*Nx2 + col])
                for row in col+1:Nx
                    fac = shmem[O_augA + (row-1)*Nx2 + col] * ip
                    shmem[O_augA + (row-1)*Nx2 + col] = zero(T)
                    for c2 in col+1:Nx2
                        shmem[O_augA + (row-1)*Nx2 + c2] -= fac * shmem[O_augA + (col-1)*Nx2 + c2]
                    end
                end
            end
            @inbounds for col in 1:Nx
                ip = inv(shmem[O_augB + (col-1)*Nx2 + col])
                for row in col+1:Nx
                    fac = shmem[O_augB + (row-1)*Nx2 + col] * ip
                    shmem[O_augB + (row-1)*Nx2 + col] = zero(T)
                    for c2 in col+1:Nx2
                        shmem[O_augB + (row-1)*Nx2 + c2] -= fac * shmem[O_augB + (col-1)*Nx2 + c2]
                    end
                end
            end
        end
        sync_threads()

        # --- Back substitution: thread j solves for RHS column Nx+j ----------
        @inbounds for row in Nx:-1:1
            sv = shmem[O_augA + (row-1)*Nx2 + Nx + j]
            for kk in row+1:Nx
                sv -= shmem[O_augA + (row-1)*Nx2 + kk] * shmem[O_augA + (kk-1)*Nx2 + Nx + j]
            end
            shmem[O_augA + (row-1)*Nx2 + Nx + j] = sv / shmem[O_augA + (row-1)*Nx2 + row]
        end
        @inbounds for row in Nx:-1:1
            sv = shmem[O_augB + (row-1)*Nx2 + Nx + j]
            for kk in row+1:Nx
                sv -= shmem[O_augB + (row-1)*Nx2 + kk] * shmem[O_augB + (kk-1)*Nx2 + Nx + j]
            end
            shmem[O_augB + (row-1)*Nx2 + Nx + j] = sv / shmem[O_augB + (row-1)*Nx2 + row]
        end
        sync_threads()

        # After back-sub:
        #   Kr[i,j] = augA[j, Nx+i] = shmem[O_augA + (j-1)*Nx2 + Nx + i]
        #   Kl[i,j] = augB[j, Nx+i] = shmem[O_augB + (j-1)*Nx2 + Nx + i]

        # --- A_new[:, j] = Kr * l.A[:, j] ------------------------------------
        @inbounds for i in 1:Nx
            sv = zero(T)
            for kk in 1:Nx
                sv += shmem[O_augA + (kk-1)*Nx2 + Nx + i] * shmem[cm(O_sAl, kk, j)]
            end
            dst_A[i, j, bl] = sv
        end

        # --- C_new[:, j] = Kr * l.C * r.A^T[:, j] + r.C[:, j] ---------------
        # t1[k] = (l.C * r.A^T)[k, j] = sum_m l.C[k,m] * r.A[j,m]
        @inbounds for i in 1:Nx
            t1 = zero(T)
            for kk in 1:Nx
                # l.C[i, kk] = shmem[cm(O_sC, i, kk)]
                # r.A[j, kk] = shmem[cm(O_sAr, j, kk)]
                t1 += shmem[cm(O_sC, i, kk)] * shmem[cm(O_sAr, j, kk)]
            end
            # C_new[i, j] = sum_k Kr[i,k] * t1[k] + r.C[i,j]
            sv = src_C[i, j, br]   # r.C[i,j]
            for kk in 1:Nx
                sv += shmem[O_augA + (kk-1)*Nx2 + Nx + i] * (begin
                    t1_kk = zero(T)
                    for mm in 1:Nx
                        t1_kk += shmem[cm(O_sC, kk, mm)] * shmem[cm(O_sAr, j, mm)]
                    end
                    t1_kk
                end)
            end
            shmem[cm(O_Ctmp, i, j)] = sv
        end

        # --- P_new[:, j] = Kl * r.P * l.A[:, j] + l.P[:, j] ----------------
        # t2[k] = (r.P * l.A)[k, j] = sum_m r.P[k,m] * l.A[m,j]
        @inbounds for i in 1:Nx
            sv = src_P[i, j, bl]   # l.P[i,j]
            for kk in 1:Nx
                t2_kk = zero(T)
                for mm in 1:Nx
                    t2_kk += shmem[cm(O_sP, kk, mm)] * shmem[cm(O_sAl, mm, j)]
                end
                sv += shmem[O_augB + (kk-1)*Nx2 + Nx + i] * t2_kk
            end
            shmem[cm(O_Ptmp, i, j)] = sv
        end
        sync_threads()

        # --- Symmetrise C_new and P_new in SMEM (race-free) ------------------
        @inbounds for i in 1:Nx
            cij = shmem[cm(O_Ctmp, i, j)];  cji = shmem[cm(O_Ctmp, j, i)]
            pij = shmem[cm(O_Ptmp, i, j)];  pji = shmem[cm(O_Ptmp, j, i)]
            dst_C[i, j, bl] = T(0.5) * (cij + cji)
            dst_P[i, j, bl] = T(0.5) * (pij + pji)
        end

        # --- Vectors (thread 1 only) ------------------------------------------
        if j == 1
            @inbounds for i in 1:Nx
                sv = src_c[i, bl]   # l.c[i]
                for kk in 1:Nx; sv -= shmem[cm(O_sC, i, kk)] * src_p[kk, br]; end
                shmem[O_vc + i] = sv   # v_c[i] = l.c - l.C * r.p
            end
            @inbounds for i in 1:Nx
                sv = src_p[i, br]   # r.p[i]
                for kk in 1:Nx; sv += shmem[cm(O_sP, i, kk)] * src_c[kk, bl]; end
                shmem[O_vp + i] = sv   # v_p[i] = r.p + r.P * l.c
            end
            @inbounds for i in 1:Nx
                sv = src_c[i, br]   # r.c[i]
                for kk in 1:Nx
                    sv += shmem[O_augA + (kk-1)*Nx2 + Nx + i] * shmem[O_vc + kk]
                end
                dst_c[i, bl] = sv   # c_new = Kr * v_c + r.c
            end
            @inbounds for i in 1:Nx
                sv = src_p[i, bl]   # l.p[i]
                for kk in 1:Nx
                    sv += shmem[O_augB + (kk-1)*Nx2 + Nx + i] * shmem[O_vp + kk]
                end
                dst_p[i, bl] = sv   # p_new = Kl * v_p + l.p
            end
        end

        CUDA.CG.sync(grid)

        # Swap ping-pong buffers
        src_A, dst_A = dst_A, src_A;  src_c, dst_c = dst_c, src_c
        src_C, dst_C = dst_C, src_C;  src_p, dst_p = dst_p, src_p
        src_P, dst_P = dst_P, src_P
        d <<= 1
    end  # while d < n

    return nothing
end

###############################################################################
#  Host wrapper
###############################################################################

function scan_coop_soa!(ws::CuBLASWorkspace{T}) where {T}
    Nx = ws.Nx;  n = ws.Thorizon + 1
    n <= 1 && return ws

    shmem_bytes = (10 * Nx * Nx + 2 * Nx) * sizeof(T)
    shmem_limit = CUDA.attribute(device(),
                      CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)
    shmem_bytes <= shmem_limit ||
        error("scan_coop_soa!: Nx=$Nx requires $(shmem_bytes÷1024) KB SMEM/block, limit is $(shmem_limit÷1024) KB")

    @cuda cooperative=true blocks=n threads=Nx shmem=shmem_bytes _coop_soa_kernel!(
        ws.dA[1], ws.dc[1], ws.dC[1], ws.dp[1], ws.dP[1],
        ws.dA[2], ws.dc[2], ws.dC[2], ws.dp[2], ws.dP[2],
        n, Nx,
    )
    CUDA.synchronize()

    # Which buffer holds the result?
    # src starts as buffer 1; we swap once per pass; result is in src after loop.
    num_passes = 0;  d = 1;  while d < n;  d <<= 1;  num_passes += 1;  end
    result_buf = isodd(num_passes) ? 2 : 1

    P_h = Array(ws.dP[result_buf])
    p_h = Array(ws.dp[result_buf])
    for k in 1:n
        s = n + 1 - k
        ws.Ps_host[k, :, :] .= P_h[:, :, s]
        ws.ps_host[k, :]    .= p_h[:, s]
    end
    return ws
end

"""
    tvlqt_coop_soa!(ws, Q, q, R, r, M, A, B, c) -> (Ps_host, ps_host)

End-to-end Riccati solve using the cooperative SoA scan.
Uses n×Nx threads (25 warps for N=100,Nx=8) for much better GPU occupancy
than `tvlqt_cooperative!` (4 warps) while requiring only one kernel launch.
"""
function tvlqt_coop_soa!(ws::CuBLASWorkspace, Q, q, R, r, M, A, B, c)
    update_leaves_cublas!(ws, Q, q, R, r, M, A, B, c)
    scan_coop_soa!(ws)
    return ws.Ps_host, ws.ps_host
end

else

scan_coop_soa!(ws) = error("scan_coop_soa! requires a functional CUDA install.")
tvlqt_coop_soa!(ws, args...) = error("tvlqt_coop_soa! requires a functional CUDA install.")

end  # if _CS_HAS_CUDA
