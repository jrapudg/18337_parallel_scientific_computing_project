###############################################################################
#  julia/pas/riccati_pas_inplace.jl
#
#  Pre-allocated, in-place variant of the parallel associative scan defined
#  in `riccati_pas.jl`.  Designed for repeated MPC-style solves where
#  allocation jitter and GC pressure dominate wall-clock variance at
#  high state dimension (nx ~ 60).
#
#  Two scan paths are exposed for direct head-to-head comparison:
#
#    1. `scan_inplace_kernel!`  -- pre-allocated double-buffered
#                                  Hillis-Steele scan.  Ping-pongs between
#                                  two GPU buffers held by the workspace,
#                                  with one final `copyto!` into
#                                  `ws.output`.  Numerically correct for
#                                  our non-commutative `⊕`.
#
#    2. `scan_inplace_cuda!`    -- in-place `CUDA.accumulate!` (GPUArrays'
#                                  segmented scan = the engine behind
#                                  `CUDA.scan!`).  This is the user-
#                                  requested `scan!`-style path.  Empirically
#                                  produces DIFFERENT (incorrect) numbers
#                                  for `⊕` vs the CPU reference -- see
#                                  `test_riccati_pas_inplace.jl` for the
#                                  diagnostic `@test_broken` annotation.
#                                  Kept here so the throughput cost of
#                                  correctness is measurable on real
#                                  hardware, and so that any future fix
#                                  in GPUArrays will flip the test green
#                                  without code changes.
#
#  Persistent state lives in an `InplaceWorkspace`:
#
#      ws.host_leaves   -- CPU scratch for leaf preparation (refilled,
#                          never reallocated).
#      ws.leaves        -- device input buffer (host_leaves uploaded).
#      ws.bufA, ws.bufB -- device double buffers for the kernel scan.
#      ws.output        -- device scan-result buffer (the persistent
#                          "state" the user calls out, akin to a stateful
#                          cuDSS solver handle).
#      ws.host_output   -- host mirror of `output`, for read-back.
#      ws.Ps_host, ws.ps_host -- final dense (P, p) on the host.
#
#  Leaf packing uses a *reversed* layout: `ws.leaves[1] = terminal`,
#  `ws.leaves[i] = leaf_{Thorizon + 1 - i}` for i=2..Thorizon+1.  This lets
#  the scan run forward (no `Base.reverse(...)` allocation per call) while
#  preserving the Sarkka-Hassan operand convention `⊕(earlier, later)`.
#
#  Usage:
#
#      include("riccati_pas.jl"); using .RiccatiPAS  # bring `⊕`, RiccatiElem, etc. into scope
#      include("riccati_pas_inplace.jl")             # this file
#
#      ws = build_workspace(RiccatiElem{Nx,Nu,T}, Thorizon)
#      Ps, ps = tvlqt_inplace_kernel!(ws, Q, q, R, r, M, A, B, c)
#      # ... later, with new problem data:
#      Ps, ps = tvlqt_inplace_kernel!(ws, Q′, q′, R′, r′, M′, A′, B′, c′)
###############################################################################

using LinearAlgebra
using StaticArrays

# Auto-load RiccatiPAS if the caller didn't.  This file is meant to be
# `include`-d as a top-level script (not a module), in line with the rest
# of the `julia/pas/` folder's style.
if !@isdefined(RiccatiPAS)
    include(joinpath(@__DIR__, "riccati_pas.jl"))
    using .RiccatiPAS
end

# CUDA is required for any of the in-place GPU paths.  The wrappers raise
# at runtime rather than at include-time so this file still parses on
# hosts without CUDA.
const _IP_HAS_CUDA = try
    @eval using CUDA
    CUDA.functional()
catch
    false
end

###############################################################################
#  Workspace
###############################################################################

"""
    InplaceWorkspace{Nx, Nu, T, L}

Persistent buffer set for repeated parallel Riccati solves.  Allocate
once via `build_workspace`; refill leaves and run `scan_inplace_*!` as
many times as you like with zero per-call heap allocation on the GPU
side and only stack-resident `StaticArrays` on the host side.

Fields:
  * `Thorizon`      -- horizon length (so ws holds Thorizon + 1 elements).
  * `host_leaves`   -- CPU `Vector{RiccatiElem{...}}` scratch for leaf
                       preparation.
  * `leaves`        -- GPU input buffer (reversed layout: index 1 is the
                       terminal block).
  * `bufA, bufB`    -- GPU double buffers ping-ponged by
                       `scan_inplace_kernel!`.  Size matches `leaves`.
  * `output`        -- GPU scan-result buffer; the persistent "state".
  * `host_output`   -- CPU mirror of `output` for read-back.
  * `Ps_host`       -- dense `T+1 × Nx × Nx` host array of the cost-to-go
                       Hessian per stage (output of `extract_PP!`).
  * `ps_host`       -- dense `T+1 × Nx` host array of the cost-to-go
                       linear term per stage.
"""
mutable struct InplaceWorkspace{Nx, Nu, T <: AbstractFloat, L}
    Thorizon::Int
    n_pad::Int         # nextpow(2, Thorizon+1) -- padded size for Blelloch scan
    host_leaves::Vector{RiccatiElem{Nx, Nu, T, L}}
    leaves::Any        # CuVector{RiccatiElem{Nx,Nu,T,L}} (typed `Any` so
    bufA::Any          # this file parses without CUDA in scope; the
    bufB::Any          # constructor below tightens these to CuVector at
    blelloch_buf::Any  # CuVector of size n_pad -- working buffer for Blelloch scan
    output::Any        # workspace-build time).
    host_output::Vector{RiccatiElem{Nx, Nu, T, L}}
    Ps_host::Array{T, 3}
    ps_host::Array{T, 2}
end

"""
    build_workspace(::Type{RiccatiElem{Nx, Nu, T}}, Thorizon)

Allocate all GPU + CPU buffers for an `Nx`/`Nu`/`T` Riccati solver of
length `Thorizon`.  Throws if CUDA isn't functional.
"""
function build_workspace(::Type{RiccatiElem{Nx, Nu, T}},
                         Thorizon::Int) where {Nx, Nu, T}
    _IP_HAS_CUDA || error("build_workspace requires a functional CUDA install.")
    L     = Nx * Nx
    Telt  = RiccatiElem{Nx, Nu, T, L}
    n     = Thorizon + 1
    n_pad = nextpow(2, n)

    host_leaves  = Vector{Telt}(undef, n)
    host_output  = Vector{Telt}(undef, n)

    leaves       = CuVector{Telt}(undef, n)
    bufA         = CuVector{Telt}(undef, n)
    bufB         = CuVector{Telt}(undef, n)
    blelloch_buf = CuVector{Telt}(undef, n_pad)
    output       = CuVector{Telt}(undef, n)

    Ps_host = Array{T}(undef, n, Nx, Nx)
    ps_host = Array{T}(undef, n, Nx)

    return InplaceWorkspace{Nx, Nu, T, L}(
        Thorizon, n_pad, host_leaves,
        leaves, bufA, bufB, blelloch_buf, output,
        host_output, Ps_host, ps_host,
    )
end

###############################################################################
#  Leaf fill -- reversed layout so the scan runs forward without
#  reverse(elems) allocations.
###############################################################################

"""
    update_leaves!(ws, Q, q, R, r, M, A, B, c)

Refill `ws.host_leaves` with the per-stage Sarkka-Hassan elements built
from the supplied stage matrices, then upload to `ws.leaves` via a
single `copyto!`.  Layout:

    ws.leaves[1]                  -- terminal block (Q_T, q_T)
    ws.leaves[i] for i=2..T+1    -- leaf for stage `Thorizon + 1 - (i-1)
                                       = Thorizon + 2 - i`

This matches a reversed input array: the existing operand convention
`src[i] ⊕ src[i-d]` ( = earlier-time ⊕ later-time ) is preserved when the
scan runs forward through `ws.leaves`.

No allocations beyond the `StaticArrays` stack temporaries inside
`leaf_elem`.
"""
function update_leaves!(ws::InplaceWorkspace{Nx, Nu, T, L},
                        Q, q, R, r, M, A, B, c) where {Nx, Nu, T, L}
    Thorizon = ws.Thorizon
    @inbounds for k in 1:Thorizon
        Ak = SMatrix{Nx, Nx, T}(view(A, k, :, :))
        Bk = SMatrix{Nx, Nu, T}(view(B, k, :, :))
        Qk = SMatrix{Nx, Nx, T}(view(Q, k, :, :))
        Rk = SMatrix{Nu, Nu, T}(view(R, k, :, :))
        Mk = SMatrix{Nx, Nu, T}(view(M, k, :, :))
        qk = SVector{Nx, T}(view(q, k, :))
        rk = SVector{Nu, T}(view(r, k, :))
        ck = SVector{Nx, T}(view(c, k, :))
        # original time `k` -> reversed index `Thorizon + 2 - k`
        ws.host_leaves[Thorizon + 2 - k] = leaf_elem(Ak, Bk, Qk, Rk, Mk,
                                                     qk, rk, ck)
    end
    QT = SMatrix{Nx, Nx, T}(view(Q, Thorizon + 1, :, :))
    qT = SVector{Nx, T}(view(q, Thorizon + 1, :))
    ws.host_leaves[1] = terminal_elem(QT, qT, RiccatiElem{Nx, Nu, T})

    copyto!(ws.leaves, ws.host_leaves)
    return ws
end

###############################################################################
#  In-place Hillis-Steele scan
###############################################################################

if _IP_HAS_CUDA

"""
    _hs_inplace_kernel!(dst, src, d, n)

One step of a Hillis-Steele scan: `dst[i] = src[i] ⊕ src[i-d]` for
`i > d`, else `dst[i] = src[i]`.  Operates on pre-allocated CuArrays;
the caller is responsible for swapping `src ↔ dst` between launches.

Operand order (`src[i] ⊕ src[i-d]`) matches the convention in
`riccati_pas.jl::_hillis_steele_kernel!` -- `src[i]` is the earlier-time
stage (larger reversed-array index = earlier original time), `src[i-d]`
is later.
"""
function _hs_inplace_kernel!(dst, src, d::Int, n::Int)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= n
        if i > d
            @inbounds dst[i] = src[i] ⊕ src[i - d]
        else
            @inbounds dst[i] = src[i]
        end
    end
    return nothing
end

"""
    scan_inplace_kernel!(ws::InplaceWorkspace) -> ws

Run the parallel associative scan over `ws.leaves` using the workspace's
pre-allocated double buffers (`ws.bufA`, `ws.bufB`).  Result is written
to `ws.output`.  Zero per-call heap allocation on the device side.

This path is numerically correct for `⊕` (matches CPU PAS / sequential
Riccati), in contrast to `scan_inplace_cuda!`.
"""
function scan_inplace_kernel!(ws::InplaceWorkspace{Nx, Nu, T, L}) where {Nx, Nu, T, L}
    n = ws.Thorizon + 1
    if n <= 1
        copyto!(ws.output, ws.leaves)
        return ws
    end

    # Seed bufA with the leaves; bufB is the first write target.
    copyto!(ws.bufA, ws.leaves)

    threads = 256
    blocks  = cld(n, threads)

    src, dst = ws.bufA, ws.bufB
    d = 1
    while d < n
        @cuda threads = threads blocks = blocks _hs_inplace_kernel!(dst, src, d, n)
        src, dst = dst, src
        d <<= 1
    end

    # `src` now holds the final scan; copy into the persistent output buffer
    # so callers always read from `ws.output` regardless of parity of log2(n).
    copyto!(ws.output, src)
    return ws
end

"""
    _blelloch_fill_kernel!(buf, id, n_real, n_pad)

Fill positions n_real+1..n_pad of `buf` with the identity element `id`.
Used to zero-pad the Blelloch working buffer before the up-sweep.
"""
function _blelloch_fill_kernel!(buf, id, n_real::Int, n_pad::Int)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if n_real < i <= n_pad
        @inbounds buf[i] = id
    end
    return nothing
end

"""
    _blelloch_set_root_kernel!(buf, id, n_pad)

Set `buf[n_pad] = id` (the Blelloch down-sweep root initialisation).
Single-thread kernel to avoid a host-side scalar write that would stall
the stream.
"""
function _blelloch_set_root_kernel!(buf, id, n_pad::Int)
    if threadIdx().x == 1 && blockIdx().x == 1
        @inbounds buf[n_pad] = id
    end
    return nothing
end

"""
    _blelloch_upsweep_kernel!(buf, d, n_pad)

One step of the Blelloch up-sweep.  For our right-to-left scan convention
(`result[i] = leaves[i] ⊕ ... ⊕ leaves[1]`, matching Hillis-Steele),
the operand order is `buf[i] ⊕ buf[i-d]` (right child ⊕ left sibling).
`n_pad` must be a power of 2.
"""
function _blelloch_upsweep_kernel!(buf, d::Int, n_pad::Int)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i   = 2 * d * idx
    if i <= n_pad
        @inbounds buf[i] = buf[i] ⊕ buf[i - d]
    end
    return nothing
end

"""
    _blelloch_downsweep_kernel!(buf, d, n_pad)

One step of the Blelloch down-sweep for the right-to-left exclusive prefix
scan.  Operand order is `left ⊕ buf[i]` (left subtree reduction ⊕ parent
prefix), which distributes suffix-exclusive sums correctly for our
non-commutative `⊕`.
"""
function _blelloch_downsweep_kernel!(buf, d::Int, n_pad::Int)
    idx  = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i    = 2 * d * idx
    if i <= n_pad
        left            = @inbounds buf[i - d]
        @inbounds buf[i - d] = buf[i]
        @inbounds buf[i]     = left ⊕ buf[i]
    end
    return nothing
end

"""
    _blelloch_to_inclusive_kernel!(output, excl_buf, leaves, n)

Convert right-to-left exclusive prefix scan `excl_buf` to inclusive:
`output[i] = leaves[i] ⊕ excl_buf[i]`.
"""
function _blelloch_to_inclusive_kernel!(output, excl_buf, leaves, n::Int)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= n
        @inbounds output[i] = leaves[i] ⊕ excl_buf[i]
    end
    return nothing
end

"""
    scan_inplace_cuda!(ws::InplaceWorkspace) -> ws

Run the parallel associative scan over `ws.leaves` using a global-memory
Blelloch (work-efficient, O(n) work) scan.  Writes the inclusive prefix
scan into `ws.output`.

Unlike `CUDA.accumulate!`, this implementation:
  * uses global memory (`ws.blelloch_buf`, pre-allocated to `ws.n_pad`),
    so there is no shared-memory size constraint;
  * uses operand ordering `buf[i] ⊕ buf[i-d]` (up-sweep) / `left ⊕ buf[i]`
    (down-sweep) / `leaves[i] ⊕ excl[i]` (inclusive step) that produces
    `result[i] = leaves[i] ⊕ ... ⊕ leaves[1]`, matching `scan_inplace_kernel!`.

Algorithm:
  1. Copy `ws.leaves[1:n]` into `ws.blelloch_buf`; fill tail with identity.
  2. Up-sweep (reduce): build partial-reduction tree bottom-up.
  3. Set `buf[n_pad] = identity` (exclusive-scan root initialisation).
  4. Down-sweep (distribute): push prefix sums down the tree.
  5. Convert exclusive → inclusive: `output[i] = leaves[i] ⊕ buf[i]`.
"""
function scan_inplace_cuda!(ws::InplaceWorkspace{Nx, Nu, T, L}) where {Nx, Nu, T, L}
    n     = ws.Thorizon + 1
    n_pad = ws.n_pad
    id    = identity_elem(RiccatiElem{Nx, Nu, T})
    threads = 256

    # 1. Load leaves into working buffer; fill padding with identity via kernel.
    copyto!(ws.blelloch_buf, 1, ws.leaves, 1, n)
    if n_pad > n
        @cuda threads=threads blocks=cld(n_pad, threads) _blelloch_fill_kernel!(
            ws.blelloch_buf, id, n, n_pad)
    end

    # 2. Up-sweep.
    d = 1
    while d < n_pad
        n_active = n_pad ÷ (2 * d)
        @cuda threads=threads blocks=cld(n_active, threads) _blelloch_upsweep_kernel!(
            ws.blelloch_buf, d, n_pad)
        d <<= 1
    end

    # 3. Set root (buf[n_pad]) to identity via a single-thread kernel.
    @cuda threads=1 blocks=1 _blelloch_set_root_kernel!(ws.blelloch_buf, id, n_pad)

    # 4. Down-sweep.
    d = n_pad ÷ 2
    while d >= 1
        n_active = n_pad ÷ (2 * d)
        @cuda threads=threads blocks=cld(n_active, threads) _blelloch_downsweep_kernel!(
            ws.blelloch_buf, d, n_pad)
        d >>= 1
    end

    # 5. Exclusive → inclusive: output[i] = leaves[i] ⊕ excl[i].
    @cuda threads=threads blocks=cld(n, threads) _blelloch_to_inclusive_kernel!(
        ws.output, ws.blelloch_buf, ws.leaves, n)

    return ws
end

else  # CUDA not functional -- stub everything so include() still works.

scan_inplace_kernel!(ws) =
    error("scan_inplace_kernel! requires a functional CUDA install.")
scan_inplace_cuda!(ws) =
    error("scan_inplace_cuda! requires a functional CUDA install.")

end  # if _IP_HAS_CUDA

###############################################################################
#  Read-back into dense host (P, p) arrays
###############################################################################

"""
    extract_PP!(ws) -> (Ps_host, ps_host)

Copy `ws.output` to host (`ws.host_output`) and unpack the per-stage
quadratic / linear cost-to-go into `ws.Ps_host` / `ws.ps_host`,
respecting the reversed scan layout.

After scanning the reversed leaves, `ws.host_output[i]` corresponds to
the (P, p) pair for original stage `Thorizon + 2 - i`.

Returns the pre-allocated `Ps_host`, `ps_host` arrays.  No new
allocations.
"""
function extract_PP!(ws::InplaceWorkspace{Nx, Nu, T, L}) where {Nx, Nu, T, L}
    copyto!(ws.host_output, ws.output)
    Thorizon = ws.Thorizon
    @inbounds for k in 1:Thorizon + 1
        i = Thorizon + 2 - k
        elem = ws.host_output[i]
        ws.Ps_host[k, :, :] .= elem.P
        ws.ps_host[k, :]    .= elem.p
    end
    return ws.Ps_host, ws.ps_host
end

###############################################################################
#  End-to-end solve wrappers
###############################################################################

"""
    tvlqt_inplace_kernel!(ws, Q, q, R, r, M, A, B, c) -> (Ps_host, ps_host)

End-to-end Riccati solve using the in-place double-buffered kernel.
All GPU-side work is allocation-free.
"""
function tvlqt_inplace_kernel!(ws::InplaceWorkspace, Q, q, R, r, M, A, B, c)
    update_leaves!(ws, Q, q, R, r, M, A, B, c)
    scan_inplace_kernel!(ws)
    return extract_PP!(ws)
end

"""
    tvlqt_inplace_cuda!(ws, Q, q, R, r, M, A, B, c) -> (Ps_host, ps_host)

End-to-end Riccati solve using the in-place `CUDA.accumulate!` path.
Same workspace, same buffers.  See `scan_inplace_cuda!` for the
correctness caveat.
"""
function tvlqt_inplace_cuda!(ws::InplaceWorkspace, Q, q, R, r, M, A, B, c)
    update_leaves!(ws, Q, q, R, r, M, A, B, c)
    scan_inplace_cuda!(ws)
    return extract_PP!(ws)
end
