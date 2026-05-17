###############################################################################
#  riccati_pas_cooperative.jl
#
#  Single-launch Hillis-Steele scan for the PAS Riccati solver.
#
#  Root cause of the existing overhead
#  ------------------------------------
#  `scan_inplace_kernel!` fires log2(N) separate @cuda calls.  Each call
#  costs ~0.5 ms of CUDA driver + synchronisation overhead on the P2000,
#  so the 7 launches for N=101 burn ~3.5 ms — the majority of the 5.3 ms
#  wall-clock time.  The actual compute (707 ⊕ ops) takes < 0.3 ms.
#
#  Fix
#  ---
#  Run all log2(N) passes inside ONE kernel launch.  Between passes, use:
#
#    • `sync_threads()`   when N+1 ≤ max_threads_per_block (≤ 1024 for all
#                         CUDA-capable GPUs).  This is the common MPC case
#                         (N ≤ 1023).  No cooperative-groups support needed.
#
#    • `CUDA.CG.sync(grid)` when N+1 > 1024.  Requires a cooperative kernel
#                         launch (`@cuda cooperative=true`).  Falls back to
#                         this path automatically.
#
#  Usage (drop-in for scan_inplace_kernel! / tvlqt_inplace_kernel!):
#
#      include("riccati_pas_inplace.jl")
#      include("riccati_pas_cooperative.jl")
#
#      ws = build_workspace(RiccatiElem{Nx,Nu,T}, Thorizon)
#      Ps, ps = tvlqt_cooperative!(ws, Q, q, R, r, M, A, B, c)
###############################################################################

if !@isdefined(RiccatiPAS)
    include(joinpath(@__DIR__, "riccati_pas.jl"))
    using .RiccatiPAS
end

if !@isdefined(InplaceWorkspace)
    include(joinpath(@__DIR__, "riccati_pas_inplace.jl"))
end

const _COOP_HAS_CUDA = try
    @eval using CUDA
    CUDA.functional()
catch
    false
end

if _COOP_HAS_CUDA

###############################################################################
#  Single-block kernel  (N+1 ≤ 1024)
#
#  One block, n threads.  All log2(n) Hillis-Steele passes run inside the
#  same kernel; sync_threads() between passes is sufficient because every
#  thread lives in the same block and all global-memory writes are flushed
#  before any thread proceeds to the next pass.
###############################################################################

function _hs_singleblock_kernel!(
    output  ::CuDeviceVector{E},
    bufA    ::CuDeviceVector{E},
    bufB    ::CuDeviceVector{E},
    leaves  ::CuDeviceVector{E},
    n       ::Int,
) where {E}
    i = threadIdx().x

    # Seed bufA from leaves
    if i <= n
        @inbounds bufA[i] = leaves[i]
    end
    sync_threads()

    # flip = false → read bufA, write bufB
    # flip = true  → read bufB, write bufA
    d    = 1
    flip = false
    while d < n
        if i <= n
            if flip
                @inbounds bufA[i] = (i > d) ? (bufB[i] ⊕ bufB[i - d]) : bufB[i]
            else
                @inbounds bufB[i] = (i > d) ? (bufA[i] ⊕ bufA[i - d]) : bufA[i]
            end
        end
        sync_threads()
        flip = !flip
        d  <<= 1
    end

    # Result lives in bufA when flip=true, bufB when flip=false
    if i <= n
        @inbounds output[i] = flip ? bufA[i] : bufB[i]
    end
    return nothing
end

###############################################################################
#  Cooperative-groups kernel  (N+1 > 1024)
#
#  Multiple blocks, grid-level synchronisation between passes.  Requires the
#  GPU to support cooperative launch (all Pascal+ GPUs do).
###############################################################################

function _hs_cooperative_kernel!(
    output  ::CuDeviceVector{E},
    bufA    ::CuDeviceVector{E},
    bufB    ::CuDeviceVector{E},
    leaves  ::CuDeviceVector{E},
    n       ::Int,
) where {E}
    grid = CUDA.CG.this_grid()
    i    = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if i <= n
        @inbounds bufA[i] = leaves[i]
    end
    CUDA.CG.sync(grid)

    d    = 1
    flip = false
    while d < n
        if i <= n
            if flip
                @inbounds bufA[i] = (i > d) ? (bufB[i] ⊕ bufB[i - d]) : bufB[i]
            else
                @inbounds bufB[i] = (i > d) ? (bufA[i] ⊕ bufA[i - d]) : bufA[i]
            end
        end
        CUDA.CG.sync(grid)
        flip = !flip
        d  <<= 1
    end

    if i <= n
        @inbounds output[i] = flip ? bufA[i] : bufB[i]
    end
    return nothing
end

###############################################################################
#  scan_cooperative!  —  dispatcher
###############################################################################

"""
    scan_cooperative!(ws::InplaceWorkspace) -> ws

Run the Hillis-Steele scan in a **single kernel launch** by synchronising
between passes with `sync_threads()` (N+1 ≤ 1024) or grid-level cooperative
groups (N+1 > 1024).  Result written to `ws.output`.

This is the primary fix for the launch-overhead bottleneck:  the existing
`scan_inplace_kernel!` fires log2(N) separate kernels; this function fires
exactly one.
"""
function scan_cooperative!(ws::InplaceWorkspace{Nx, Nu, T, L}) where {Nx, Nu, T, L}
    n = ws.Thorizon + 1
    n <= 1 && (copyto!(ws.output, ws.leaves); return ws)

    max_threads = CUDA.attribute(device(),
                      CUDA.DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)

    if n <= max_threads
        # Single block: one kernel launch, sync_threads() between passes.
        @cuda blocks=1 threads=n _hs_singleblock_kernel!(
            ws.output, ws.bufA, ws.bufB, ws.leaves, n)
    else
        # Multiple blocks: cooperative launch required.
        threads = 256
        blocks  = cld(n, threads)
        @cuda cooperative=true blocks=blocks threads=threads _hs_cooperative_kernel!(
            ws.output, ws.bufA, ws.bufB, ws.leaves, n)
    end
    return ws
end

###############################################################################
#  tvlqt_cooperative!  —  end-to-end drop-in
###############################################################################

"""
    tvlqt_cooperative!(ws, Q, q, R, r, M, A, B, c) -> (Ps_host, ps_host)

End-to-end Riccati solve using the single-launch cooperative scan.
Drop-in replacement for `tvlqt_inplace_kernel!`.
"""
function tvlqt_cooperative!(ws::InplaceWorkspace, Q, q, R, r, M, A, B, c)
    update_leaves!(ws, Q, q, R, r, M, A, B, c)
    scan_cooperative!(ws)
    return extract_PP!(ws)
end

else  # CUDA not functional

scan_cooperative!(ws) =
    error("scan_cooperative! requires a functional CUDA install.")
tvlqt_cooperative!(ws, args...) =
    error("tvlqt_cooperative! requires a functional CUDA install.")

end  # if _COOP_HAS_CUDA
