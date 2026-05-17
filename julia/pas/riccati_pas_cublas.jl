###############################################################################
#  riccati_pas_cublas.jl
#
#  cuBLAS-backed PAS Riccati scan — supports large Nx (e.g. 60).
#
#  Leaf ordering (matches RiccatiPAS.build_leaves + reversed scan):
#    slot 1        = terminal element  (A=0, c=0, C=0, p=qT, P=QT)
#    slot s (s>1)  = time step k = Thorizon+2-s   (s=2→k=T, s=n→k=1)
#
#  Usage:
#      include("riccati_pas_cublas.jl")
#      ws = build_cublas_workspace(Nx, Nu, Float64, Thorizon)
#      Ps, ps = tvlqt_cublas!(ws, Q, q, R, r, M, A, B, c)
###############################################################################

const _CB_HAS_CUDA = try
    @eval using CUDA
    @eval using LinearAlgebra
    CUDA.functional()
catch
    false
end

if _CB_HAS_CUDA

###############################################################################
#  Workspace
###############################################################################

struct CuBLASWorkspace{T <: AbstractFloat}
    Nx        ::Int
    Nu        ::Int
    Thorizon  ::Int
    dA ::NTuple{2, CuArray{T, 3}}   # [Nx, Nx, n]  n = Thorizon+1
    dc ::NTuple{2, CuMatrix{T}}      # [Nx, n]
    dC ::NTuple{2, CuArray{T, 3}}
    dp ::NTuple{2, CuMatrix{T}}
    dP ::NTuple{2, CuArray{T, 3}}
    Ps_host ::Array{T, 3}            # [n, Nx, Nx]  output on host
    ps_host ::Array{T, 2}            # [n, Nx]
end

function build_cublas_workspace(Nx::Int, Nu::Int, ::Type{T},
                                Thorizon::Int) where {T}
    n = Thorizon + 1
    mk3 = () -> CUDA.zeros(T, Nx, Nx, n)
    mk2 = () -> CUDA.zeros(T, Nx, n)
    return CuBLASWorkspace{T}(
        Nx, Nu, Thorizon,
        (mk3(), mk3()), (mk2(), mk2()),
        (mk3(), mk3()), (mk2(), mk2()),
        (mk3(), mk3()),
        Array{T}(undef, n, Nx, Nx),
        Array{T}(undef, n, Nx),
    )
end

###############################################################################
#  Leaf-fill kernel
#
#  Fills in REVERSED order:
#    slot 1   = terminal  (A=0, c=0, C=0, p=qT, P=QT)
#    slot s>1 = time step k = Thorizon+2-s
#
#  Grid  : (n,)  blocks — one per slot
#  Block : (Nx,) threads — one per row
###############################################################################

function _fill_leaves_kernel!(
    dA::CuDeviceArray{T,3}, dc::CuDeviceMatrix{T},
    dC::CuDeviceArray{T,3}, dp::CuDeviceMatrix{T},
    dP::CuDeviceArray{T,3},
    hA::CuDeviceArray{T,3}, hB::CuDeviceArray{T,3},
    hQ::CuDeviceArray{T,3}, hR::CuDeviceArray{T,3},
    hM::CuDeviceArray{T,3},
    hq::CuDeviceMatrix{T},  hr::CuDeviceMatrix{T},
    hc::CuDeviceMatrix{T},
    Nx::Int, Nu::Int, Thorizon::Int,
) where {T}
    s  = blockIdx().x    # slot index 1..n
    ri = threadIdx().x   # row index  1..Nx

    n = Thorizon + 1
    s > n  && return nothing
    ri > Nx && return nothing

    if s == 1
        # Terminal: A=0, c=0, C=0, p=qT, P=QT
        @inbounds for j in 1:Nx
            dA[ri, j, s] = zero(T)
            dC[ri, j, s] = zero(T)
            dP[ri, j, s] = T(0.5) * (hQ[ri, j, n] + hQ[j, ri, n])
        end
        @inbounds dc[ri, s] = zero(T)
        @inbounds dp[ri, s] = hq[ri, n]
        return nothing
    end

    # time step index: s=2 → k=Thorizon, s=n → k=1
    k = Thorizon + 2 - s

    # Rinv = R[k]^{-1} via Gauss–Jordan (replicated per thread, max Nu=16)
    Rinv = MMatrix{16, 16, T}(undef)
    Rmat = MMatrix{16, 16, T}(undef)
    @inbounds for ii in 1:Nu, jj in 1:Nu
        Rmat[ii, jj] = hR[ii, jj, k]
        Rinv[ii, jj] = (ii == jj) ? one(T) : zero(T)
    end
    @inbounds for col in 1:Nu
        ip = inv(Rmat[col, col])
        for row in col+1:Nu
            fac = Rmat[row, col] * ip
            Rmat[row, col] = zero(T)
            for c2 in col+1:Nu; Rmat[row, c2] -= fac * Rmat[col, c2]; end
            for c2 in 1:Nu;     Rinv[row, c2] -= fac * Rinv[col, c2]; end
        end
    end
    @inbounds for col in Nu:-1:1
        id = inv(Rmat[col, col])
        for c2 in 1:Nu; Rinv[col, c2] *= id; end
        for row in 1:col-1
            fac = Rmat[row, col]; Rmat[row, col] = zero(T)
            for c2 in 1:Nu; Rinv[row, c2] -= fac * Rinv[col, c2]; end
        end
    end

    BRinv_row = MVector{16, T}(undef)
    MRinv_row = MVector{16, T}(undef)
    @inbounds for j in 1:Nu
        sb = zero(T); sm = zero(T)
        for l in 1:Nu
            sb += hB[ri, l, k] * Rinv[l, j]
            sm += hM[ri, l, k] * Rinv[l, j]
        end
        BRinv_row[j] = sb
        MRinv_row[j] = sm
    end

    @inbounds for j in 1:Nx
        sv = hA[ri, j, k]
        for l in 1:Nu; sv -= BRinv_row[l] * hM[j, l, k]; end
        dA[ri, j, s] = sv
    end

    sv = hc[ri, k]
    @inbounds for l in 1:Nu; sv -= BRinv_row[l] * hr[l, k]; end
    @inbounds dc[ri, s] = sv

    # C = B R^{-1} B^T  (symmetric by construction)
    @inbounds for j in 1:Nx
        sv = zero(T)
        for l in 1:Nu; sv += BRinv_row[l] * hB[j, l, k]; end
        dC[ri, j, s] = sv
    end

    sv = hq[ri, k]
    @inbounds for l in 1:Nu; sv -= MRinv_row[l] * hr[l, k]; end
    @inbounds dp[ri, s] = sv

    @inbounds for j in 1:Nx
        sv = hQ[ri, j, k]
        for l in 1:Nu; sv -= MRinv_row[l] * hM[j, l, k]; end
        dP[ri, j, s] = sv
    end

    return nothing
end

###############################################################################
#  Linear-solve + vector kernel
#
#  For each active pair b = 1..m  (b_full = b + d):
#    Mr = I + l.C * r.P  →  Kr = r.A * Mr^{-1}
#    Ml = I + r.P * l.C  →  Kl = l.A^T * Ml^{-1}
#
#  Solves via:  Mr^T * X = r.A^T  →  Kr = X^T
#               Ml^T * Y = l.A    →  Kl = Y^T
#
#  Takes FULL n-sized arrays + offset d.
#  Left operand  uses slots b+d (b = blockIdx().x).
#  Right operand uses slots b.
#
#  shmem per block: (4 Nx^2 + 2 Nx) * sizeof(T)
#  Grid : (m,)  Block: (Nx,)
###############################################################################

function _pas_solve_kernel!(
    Kr_out ::CuDeviceArray{T, 3},
    Kl_out ::CuDeviceArray{T, 3},
    cn_out ::CuDeviceMatrix{T},
    pn_out ::CuDeviceMatrix{T},
    srcA   ::CuDeviceArray{T, 3},
    srcC   ::CuDeviceArray{T, 3},
    srcP   ::CuDeviceArray{T, 3},
    srcc   ::CuDeviceMatrix{T},
    srcp   ::CuDeviceMatrix{T},
    n::Int, d::Int, Nx::Int,
) where {T}
    b  = blockIdx().x    # 1..m, m = n-d
    j  = threadIdx().x   # 1..Nx

    m = n - d
    b > m  && return nothing
    j > Nx && return nothing

    bl = b + d   # left operand slot (d+1..n)
    br = b       # right operand slot (1..m)

    Nx2 = 2 * Nx
    shmem = @cuDynamicSharedMem(T, 4 * Nx * Nx + 2 * Nx)

    # Fill augA = [Mr^T | r.A^T],  augB = [Ml^T | l.A]
    # Mr^T[i,j] = Mr[j,i] = delta(i,j) + (lC * rP)[j,i]
    @inbounds for i in 1:Nx
        sv = zero(T)
        for kk in 1:Nx; sv += srcC[j, kk, bl] * srcP[kk, i, br]; end
        shmem[(i-1)*Nx2 + j]        = sv + (i == j ? one(T) : zero(T))
        shmem[(i-1)*Nx2 + Nx + j]   = srcA[j, i, br]   # r.A^T[i,j]

        sv = zero(T)
        for kk in 1:Nx; sv += srcP[j, kk, br] * srcC[kk, i, bl]; end
        shmem[2*Nx*Nx + (i-1)*Nx2 + j]        = sv + (i == j ? one(T) : zero(T))
        shmem[2*Nx*Nx + (i-1)*Nx2 + Nx + j]   = srcA[i, j, bl]   # l.A[i,j]
    end
    sync_threads()

    # Forward elimination (thread 1 drives)
    if j == 1
        @inbounds for col in 1:Nx
            ip = inv(shmem[(col-1)*Nx2 + col])
            for row in col+1:Nx
                fac = shmem[(row-1)*Nx2 + col] * ip
                shmem[(row-1)*Nx2 + col] = zero(T)
                for c2 in col+1:Nx2
                    shmem[(row-1)*Nx2 + c2] -= fac * shmem[(col-1)*Nx2 + c2]
                end
            end
        end
        @inbounds for col in 1:Nx
            ip = inv(shmem[2*Nx*Nx + (col-1)*Nx2 + col])
            for row in col+1:Nx
                fac = shmem[2*Nx*Nx + (row-1)*Nx2 + col] * ip
                shmem[2*Nx*Nx + (row-1)*Nx2 + col] = zero(T)
                for c2 in col+1:Nx2
                    shmem[2*Nx*Nx + (row-1)*Nx2 + c2] -= fac * shmem[2*Nx*Nx + (col-1)*Nx2 + c2]
                end
            end
        end
    end
    sync_threads()

    # Back substitution: thread j solves for RHS column Nx+j
    @inbounds for row in Nx:-1:1
        sv = shmem[(row-1)*Nx2 + Nx + j]
        for kk in row+1:Nx
            sv -= shmem[(row-1)*Nx2 + kk] * shmem[(kk-1)*Nx2 + Nx + j]
        end
        shmem[(row-1)*Nx2 + Nx + j] = sv / shmem[(row-1)*Nx2 + row]
    end
    @inbounds for row in Nx:-1:1
        sv = shmem[2*Nx*Nx + (row-1)*Nx2 + Nx + j]
        for kk in row+1:Nx
            sv -= shmem[2*Nx*Nx + (row-1)*Nx2 + kk] * shmem[2*Nx*Nx + (kk-1)*Nx2 + Nx + j]
        end
        shmem[2*Nx*Nx + (row-1)*Nx2 + Nx + j] = sv / shmem[2*Nx*Nx + (row-1)*Nx2 + row]
    end
    sync_threads()

    # shmem[(i-1)*Nx2 + Nx + j] = X[i,j]  (Mr^{-T} r.A^T)
    # Kr[i,j] = X[j,i] = shmem[(j-1)*Nx2 + Nx + i]
    @inbounds for i in 1:Nx
        Kr_out[i, j, bl] = shmem[(j-1)*Nx2 + Nx + i]
        Kl_out[i, j, bl] = shmem[2*Nx*Nx + (j-1)*Nx2 + Nx + i]
    end

    # Vectors (thread 1 only — reads from shmem, no extra global I/O needed)
    if j == 1
        @inbounds for i in 1:Nx
            sv = srcc[i, bl]
            for kk in 1:Nx; sv -= srcC[i, kk, bl] * srcp[kk, br]; end
            shmem[4*Nx*Nx + i] = sv          # v_c[i]
        end
        @inbounds for i in 1:Nx
            sv = srcp[i, br]
            for kk in 1:Nx; sv += srcP[i, kk, br] * srcc[kk, bl]; end
            shmem[4*Nx*Nx + Nx + i] = sv     # v_p[i]
        end
        @inbounds for i in 1:Nx
            sv = srcc[i, br]   # r.c
            for jj in 1:Nx
                sv += shmem[(jj-1)*Nx2 + Nx + i] * shmem[4*Nx*Nx + jj]
            end
            cn_out[i, bl] = sv
        end
        @inbounds for i in 1:Nx
            sv = srcp[i, bl]   # l.p
            for jj in 1:Nx
                sv += shmem[2*Nx*Nx + (jj-1)*Nx2 + Nx + i] * shmem[4*Nx*Nx + Nx + jj]
            end
            pn_out[i, bl] = sv
        end
    end

    return nothing
end

###############################################################################
#  Symmetrisation kernel
#  Grid  : (m,)      Block : (Nx, Nx)
###############################################################################

function _sym_kernel!(C::CuDeviceArray{T,3}, P::CuDeviceArray{T,3},
                      d::Int, m::Int) where {T}
    b = blockIdx().x + d   # actual slot: d+1..d+m
    i = threadIdx().x
    j = threadIdx().y
    b > d + m && return nothing
    # Read both [i,j] and [j,i] before sync to avoid read-write races
    @inbounds cij = C[i, j, b];  @inbounds cji = C[j, i, b]
    @inbounds pij = P[i, j, b];  @inbounds pji = P[j, i, b]
    sync_threads()
    @inbounds C[i, j, b] = T(0.5) * (cij + cji)
    @inbounds P[i, j, b] = T(0.5) * (pij + pji)
    return nothing
end

###############################################################################
#  One Hillis-Steele pass: dst[b] = src[b] ⊕ src[b-d]  for b > d
###############################################################################

function _pas_pass_cublas!(
    dstA, dstc, dstC, dstp, dstP,
    srcA, srcc, srcC, srcp, srcP,
    d::Int, n::Int, Nx::Int,
    Kr_buf, Kl_buf, tmp1, tmp2,
)
    T = eltype(srcA)
    m = n - d

    # Copy pass (b = 1..d)
    if d > 0
        copyto!(view(dstA, :, :, 1:d), view(srcA, :, :, 1:d))
        copyto!(view(dstc, :, 1:d),    view(srcc, :, 1:d))
        copyto!(view(dstC, :, :, 1:d), view(srcC, :, :, 1:d))
        copyto!(view(dstp, :, 1:d),    view(srcp, :, 1:d))
        copyto!(view(dstP, :, :, 1:d), view(srcP, :, :, 1:d))
    end

    # Solve kernel: Kr, Kl (stored at slots d+1..n), c_new, p_new
    shmem_bytes = (4 * Nx * Nx + 2 * Nx) * sizeof(T)
    @cuda blocks=m threads=Nx shmem=shmem_bytes _pas_solve_kernel!(
        Kr_buf, Kl_buf, dstc, dstp,
        srcA, srcC, srcP, srcc, srcp,
        n, d, Nx,
    )

    # cuBLAS strided-batched GEMMs on contiguous view slices (AbstractArray{T,3})
    # Active batch: positions d+1..n
    KrV = view(Kr_buf, :, :, d+1:n)
    KlV = view(Kl_buf, :, :, d+1:n)
    lAV = view(srcA,   :, :, d+1:n)
    rAV = view(srcA,   :, :, 1:m)
    lCV = view(srcC,   :, :, d+1:n)
    rCV = view(srcC,   :, :, 1:m)
    rPV = view(srcP,   :, :, 1:m)
    lPV = view(srcP,   :, :, d+1:n)
    dAV = view(dstA,   :, :, d+1:n)
    dCV = view(dstC,   :, :, d+1:n)
    dPV = view(dstP,   :, :, d+1:n)
    t1V = view(tmp1,   :, :, d+1:n)
    t2V = view(tmp2,   :, :, d+1:n)

    # A_new = Kr * l.A
    CUDA.CUBLAS.gemm_strided_batched!('N', 'N', one(T), KrV, lAV, zero(T), dAV)

    # C_new = Kr * l.C * r.A^T + r.C
    CUDA.CUBLAS.gemm_strided_batched!('N', 'N', one(T), KrV, lCV, zero(T), t1V)
    copyto!(dCV, rCV)
    CUDA.CUBLAS.gemm_strided_batched!('N', 'T', one(T), t1V, rAV, one(T), dCV)

    # P_new = Kl * r.P * l.A + l.P
    CUDA.CUBLAS.gemm_strided_batched!('N', 'N', one(T), KlV, rPV, zero(T), t2V)
    copyto!(dPV, lPV)
    CUDA.CUBLAS.gemm_strided_batched!('N', 'N', one(T), t2V, lAV, one(T), dPV)

    # Symmetrise C_new and P_new (2D thread block avoids races)
    CUDA.synchronize()
    Nx_t = min(Nx, 32)
    @cuda blocks=m threads=(Nx_t, Nx_t) _sym_kernel!(dstC, dstP, d, m)
end

###############################################################################
#  Hillis-Steele scan
###############################################################################

function scan_cublas!(ws::CuBLASWorkspace{T}) where {T}
    Nx = ws.Nx;  n = ws.Thorizon + 1
    n <= 1 && return ws

    Kr   = CUDA.zeros(T, Nx, Nx, n)
    Kl   = CUDA.zeros(T, Nx, Nx, n)
    tmp1 = CUDA.zeros(T, Nx, Nx, n)
    tmp2 = CUDA.zeros(T, Nx, Nx, n)

    src, dst = 1, 2
    d = 1
    while d < n
        _pas_pass_cublas!(
            ws.dA[dst], ws.dc[dst], ws.dC[dst], ws.dp[dst], ws.dP[dst],
            ws.dA[src], ws.dc[src], ws.dC[src], ws.dp[src], ws.dP[src],
            d, n, Nx, Kr, Kl, tmp1, tmp2,
        )
        src, dst = dst, src
        d <<= 1
    end

    CUDA.synchronize()
    P_h = Array(ws.dP[src])
    p_h = Array(ws.dp[src])
    # slot s → time Thorizon+2-s; Ps_host[k] needs slot n+1-k
    for k in 1:n
        s = n + 1 - k
        ws.Ps_host[k, :, :] .= P_h[:, :, s]
        ws.ps_host[k, :]    .= p_h[:, s]
    end
    return ws
end

###############################################################################
#  Leaf update
###############################################################################

function update_leaves_cublas!(ws::CuBLASWorkspace{T},
                               Q, q, R, r, M, A, B, c) where {T}
    Nx = ws.Nx;  Nu = ws.Nu;  n = ws.Thorizon + 1

    dQ3 = permutedims(CuArray{T}(Q), (2, 3, 1))
    dq2 = permutedims(CuArray{T}(q), (2, 1))
    dR3 = permutedims(CuArray{T}(R), (2, 3, 1))
    dr2 = permutedims(CuArray{T}(r), (2, 1))
    dM3 = permutedims(CuArray{T}(M), (2, 3, 1))
    dA3 = permutedims(CuArray{T}(A), (2, 3, 1))
    dB3 = permutedims(CuArray{T}(B), (2, 3, 1))
    dc2 = permutedims(CuArray{T}(c), (2, 1))

    @cuda blocks=n threads=Nx _fill_leaves_kernel!(
        ws.dA[1], ws.dc[1], ws.dC[1], ws.dp[1], ws.dP[1],
        dA3, dB3, dQ3, dR3, dM3, dq2, dr2, dc2,
        Nx, Nu, ws.Thorizon,
    )
    CUDA.synchronize()
    return ws
end

###############################################################################
#  Top-level wrapper
###############################################################################

"""
    tvlqt_cublas!(ws, Q, q, R, r, M, A, B, c) -> (Ps_host, ps_host)

End-to-end PAS Riccati solve using cuBLAS strided-batched GEMM.
Supports any Nx; does not rely on StaticArrays.
"""
function tvlqt_cublas!(ws::CuBLASWorkspace, Q, q, R, r, M, A, B, c)
    update_leaves_cublas!(ws, Q, q, R, r, M, A, B, c)
    scan_cublas!(ws)
    return ws.Ps_host, ws.ps_host
end

else  # CUDA not functional

build_cublas_workspace(args...; kwargs...) =
    error("build_cublas_workspace requires a functional CUDA install.")
update_leaves_cublas!(args...) =
    error("update_leaves_cublas! requires a functional CUDA install.")
tvlqt_cublas!(args...) =
    error("tvlqt_cublas! requires a functional CUDA install.")

end  # if _CB_HAS_CUDA
