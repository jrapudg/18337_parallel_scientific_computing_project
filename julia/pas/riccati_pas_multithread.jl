###############################################################################
#  riccati_pas_multithread.jl
#
#  Multi-threaded Hillis-Steele scan for the PAS Riccati solver.
#
#  Problem with the single-thread kernel in riccati_pas_inplace.jl:
#    * Only N threads are launched per kernel pass (N = horizon + 1).
#    * For typical horizons (N ~ 100) this is <<< the GPU's warp capacity,
#      leaving most CUDA cores idle and preventing memory-latency hiding.
#
#  Strategy: launch Nx threads per element pair (one thread per output column).
#    * Each thread independently computes the full linear solves Kr and Kl
#      (replicated Nx times — acceptable since the solve is O(Nx^3) and small).
#    * Thread j writes column j of A_new, C_new, P_new to shared memory.
#    * Thread 1 writes the two Nx-vectors, symmetrises C_new and P_new,
#      assembles the full RiccatiElem and writes to global memory.
#
#  Expected benefit: most visible at Nx >= 8 and N >= 100, where the GPU
#  utilisation of the single-thread kernel is < 10%.  With Nx threads per pair
#  the warp count increases Nx-fold, giving better memory-latency hiding.
#
#  Usage (drop-in for tvlqt_inplace_kernel!):
#
#      include("riccati_pas_inplace.jl")        # defines InplaceWorkspace
#      include("riccati_pas_multithread.jl")    # this file
#
#      ws = build_workspace(RiccatiElem{Nx,Nu,T}, Thorizon)
#      Ps, ps = tvlqt_mt_kernel!(ws, Q, q, R, r, M, A, B, c)
#
#  The workspace type (InplaceWorkspace) is unchanged — only the scan kernel
#  is replaced; leaf packing, read-back, and forward pass are reused as-is.
###############################################################################

if !@isdefined(RiccatiPAS)
    include(joinpath(@__DIR__, "riccati_pas.jl"))
    using .RiccatiPAS
end

if !@isdefined(InplaceWorkspace)
    include(joinpath(@__DIR__, "riccati_pas_inplace.jl"))
end

const _MT_HAS_CUDA = try
    @eval using CUDA
    CUDA.functional()
catch
    false
end

if _MT_HAS_CUDA

using StaticArrays

###############################################################################
#  GPU-safe Nx×Nx linear solve — local copy so this file has no dependency
#  on RiccatiPAS private internals.
###############################################################################

@inline function _mt_square_solve(A::SMatrix{N,N,T},
                                  B::SMatrix{N,M,T}) where {N,M,T}
    Ab = MMatrix{N, N+M, T}(undef)
    @inbounds for i in 1:N
        for j in 1:N;  Ab[i,j]   = A[i,j]; end
        for j in 1:M;  Ab[i,N+j] = B[i,j]; end
    end
    @inbounds for k in 1:N
        pvt = k; mx = abs(Ab[k,k])
        for i in k+1:N
            v = abs(Ab[i,k]); if v > mx; mx = v; pvt = i; end
        end
        if pvt != k
            for j in 1:N+M; Ab[k,j], Ab[pvt,j] = Ab[pvt,j], Ab[k,j]; end
        end
        inv_kk = inv(Ab[k,k])
        for i in k+1:N
            fac = Ab[i,k] * inv_kk; Ab[i,k] = zero(T)
            for j in k+1:N+M; Ab[i,j] -= fac * Ab[k,j]; end
        end
    end
    @inbounds for j in 1:M
        for i in N:-1:1
            s = Ab[i,N+j]
            for l in i+1:N; s -= Ab[i,l] * Ab[l,N+j]; end
            Ab[i,N+j] = s / Ab[i,i]
        end
    end
    res = MMatrix{N,M,T}(undef)
    @inbounds for j in 1:M, i in 1:N; res[i,j] = Ab[i,N+j]; end
    return SMatrix{N,M,T}(res)
end

# A / B  ≡  (Bᵀ \ Aᵀ)ᵀ
@inline function _mt_rdiv(A::SMatrix{M,N,T}, B::SMatrix{N,N,T}) where {M,N,T}
    Xt = _mt_square_solve(SMatrix{N,N,T}(B'), SMatrix{N,M,T}(A'))
    return SMatrix{M,N,T}(Xt')
end

###############################################################################
#  Multi-threaded Hillis-Steele step kernel
#
#  Grid  : (n,)   — one block per element pair
#  Block : (Nx,)  — one thread per output column
#
#  Shared memory layout (per block, (3L + 2Nx) × sizeof(T) bytes):
#    shmem[1        : L]          A_new  (column-major)
#    shmem[L+1      : 2L]         C_new  (column-major, pre-symmetrisation)
#    shmem[2L+1     : 3L]         P_new  (column-major, pre-symmetrisation)
#    shmem[3L+1     : 3L+Nx]      c_new
#    shmem[3L+Nx+1  : 3L+2Nx]     p_new
###############################################################################

function _hs_mt_kernel!(
    dst::CuDeviceVector{RiccatiElem{Nx, Nu, T, L}},
    src::CuDeviceVector{RiccatiElem{Nx, Nu, T, L}},
    d::Int, n::Int,
) where {Nx, Nu, T, L}

    b = blockIdx().x    # element index, 1..n
    j = threadIdx().x   # column index,  1..Nx

    b > n && return nothing

    @inbounds l = src[b]

    if b <= d
        j == 1 && (@inbounds dst[b] = l)
        return nothing
    end

    @inbounds r = src[b - d]

    # ---- replicated solve (each thread independently; no sync needed) -------
    Iₙ = SMatrix{Nx, Nx, T}(I)
    Kr = _mt_rdiv(r.A,                   Iₙ + l.C * r.P)
    Kl = _mt_rdiv(SMatrix{Nx, Nx, T}(l.A'), Iₙ + r.P * l.C)

    # ---- column j of the three Nx×Nx output matrices -----------------------
    lA_col_j  = SVector{Nx, T}(l.A[:, j])
    rAt_col_j = SVector{Nx, T}(r.A[j, :])   # = r.Aᵀ[:, j]

    Kr_lA_j  = Kr * lA_col_j
    KrC_j    = (Kr * l.C) * rAt_col_j
    KlP_j    = (Kl * r.P) * lA_col_j

    shmem = @cuDynamicSharedMem(T, 3 * L + 2 * Nx)

    @inbounds for i in 1:Nx
        shmem[          (j-1)*Nx + i] = Kr_lA_j[i]
        shmem[L       + (j-1)*Nx + i] = KrC_j[i] + r.C[i, j]
        shmem[2*L     + (j-1)*Nx + i] = KlP_j[i] + l.P[i, j]
    end

    # ---- vectors + assembly (thread 1 only) --------------------------------
    if j == 1
        c_new = Kr * (l.c - l.C * r.p) + r.c
        p_new = Kl * (r.p + r.P * l.c) + l.p
        @inbounds for k in 1:Nx
            shmem[3*L      + k] = c_new[k]
            shmem[3*L + Nx + k] = p_new[k]
        end
    end

    sync_threads()

    if j == 1
        # Assemble A_new (no symmetrisation needed)
        A_new = SMatrix{Nx, Nx, T, L}(ntuple(k -> @inbounds(shmem[k]), Val(L)))

        # Symmetrise C_new and P_new in registers
        C_mv = MMatrix{Nx, Nx, T, L}(undef)
        P_mv = MMatrix{Nx, Nx, T, L}(undef)
        @inbounds for jj in 1:Nx, ii in 1:Nx
            C_mv[ii, jj] = T(0.5) * (shmem[L   + (jj-1)*Nx + ii] +
                                      shmem[L   + (ii-1)*Nx + jj])
            P_mv[ii, jj] = T(0.5) * (shmem[2*L + (jj-1)*Nx + ii] +
                                      shmem[2*L + (ii-1)*Nx + jj])
        end
        C_new = SMatrix(C_mv)
        P_new = SMatrix(P_mv)

        c_new = SVector{Nx, T}(ntuple(k -> @inbounds(shmem[3*L      + k]), Val(Nx)))
        p_new = SVector{Nx, T}(ntuple(k -> @inbounds(shmem[3*L + Nx + k]), Val(Nx)))

        @inbounds dst[b] = RiccatiElem{Nx, Nu, T}(A_new, c_new, C_new, p_new, P_new)
    end

    return nothing
end

###############################################################################
#  scan_mt_kernel! — Hillis-Steele scan using the multi-threaded step kernel
###############################################################################

"""
    scan_mt_kernel!(ws::InplaceWorkspace) -> ws

Run the parallel associative scan over `ws.leaves` using the multi-threaded
Hillis-Steele kernel.  Launches Nx threads per element pair instead of one,
improving GPU utilisation on small horizons where N << warp capacity.

Uses the same `ws.bufA` / `ws.bufB` double buffers as `scan_inplace_kernel!`;
result is written to `ws.output`.
"""
function scan_mt_kernel!(ws::InplaceWorkspace{Nx, Nu, T, L}) where {Nx, Nu, T, L}
    n = ws.Thorizon + 1
    n <= 1 && (copyto!(ws.output, ws.leaves); return ws)

    copyto!(ws.bufA, ws.leaves)

    shmem_bytes = (3 * L + 2 * Nx) * sizeof(T)
    src, dst = ws.bufA, ws.bufB
    d = 1
    while d < n
        @cuda blocks=n threads=Nx shmem=shmem_bytes _hs_mt_kernel!(dst, src, d, n)
        src, dst = dst, src
        d <<= 1
    end

    copyto!(ws.output, src)
    return ws
end

###############################################################################
#  tvlqt_mt_kernel! — end-to-end drop-in for tvlqt_inplace_kernel!
###############################################################################

"""
    tvlqt_mt_kernel!(ws, Q, q, R, r, M, A, B, c) -> (Ps_host, ps_host)

End-to-end Riccati solve using the multi-threaded Hillis-Steele scan.
Drop-in replacement for `tvlqt_inplace_kernel!` — same workspace, same
inputs, same outputs.
"""
function tvlqt_mt_kernel!(ws::InplaceWorkspace, Q, q, R, r, M, A, B, c)
    update_leaves!(ws, Q, q, R, r, M, A, B, c)
    scan_mt_kernel!(ws)
    return extract_PP!(ws)
end

else  # CUDA not functional

scan_mt_kernel!(ws) =
    error("scan_mt_kernel! requires a functional CUDA install.")
tvlqt_mt_kernel!(ws, args...) =
    error("tvlqt_mt_kernel! requires a functional CUDA install.")

end  # if _MT_HAS_CUDA
