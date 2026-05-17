###############################################################################
#  julia/pas/riccati_pas_scanbang.jl
#
#  CUDA.accumulate!/scan!-style variant of the PAS Riccati scan.
#
#  CUDA.jl on this machine does not expose a `CUDA.scan!` binding; its
#  mutating inclusive scan is `accumulate!(op, output, input; kw...)`.
#  This file keeps the requested scan! execution model explicit:
#
#      scan!(op, output, input; init)
#
#  and routes it to the available mutating CUDA scan backend.  The input and
#  output buffers live in the existing `InplaceWorkspace` from
#  `riccati_pas_inplace.jl`, so both buffers are allocated once and reused
#  across repeated MPC solves.
#
#  Important ordering note:
#  `ws.leaves` is stored reversed:
#
#      [terminal, leaf_T, leaf_{T-1}, ..., leaf_1]
#
#  Base/GPUArrays `accumulate!` computes a left prefix
#      output[i] = op(output[i-1], input[i]).
#  The Riccati merge expects `earlier ⊕ later`, so the operator supplied to
#  the scan is `RiccatiPAS._pas_combine_flipped(prev, nxt) = nxt ⊕ prev`.
###############################################################################

using LinearAlgebra
using StaticArrays

if !@isdefined(RiccatiPAS)
    include(joinpath(@__DIR__, "riccati_pas.jl"))
    using .RiccatiPAS
end

if !@isdefined(InplaceWorkspace)
    include(joinpath(@__DIR__, "riccati_pas_inplace.jl"))
end

const _SB_HAS_CUDA = try
    @eval using CUDA
    CUDA.functional()
catch
    false
end

"""
    scan!(op, output, input; init=nothing)

Mutating inclusive scan wrapper with the signature requested for the
Riccati PAS path.  On current CUDA.jl, this delegates to
`accumulate!(op, output, input; init=init)` when `init` is supplied and to
`accumulate!(op, output, input)` otherwise.

The wrapper exists because `CUDA.scan!` is not defined in the installed
CUDA.jl version, while `accumulate!` is the actual mutating GPU scan API.
"""
function scan!(op, output, input; init = nothing)
    _SB_HAS_CUDA || error("scan! requires a functional CUDA install.")
    if init === nothing
        accumulate!(op, output, input)
    else
        accumulate!(op, output, input; init = init)
    end
    return output
end

scan_bang!(op, output, input; init = nothing) =
    scan!(op, output, input; init = init)

"""
    scan_inplace_scanbang!(ws) -> ws

Run the PAS scan using the mutating CUDA scan backend and write directly
into the persistent `ws.output` buffer.  No scan result buffer is
allocated inside this call.

This is the direct `scan!(op, output, input; init)`-style path for
comparison with the previous:

  * `tvlqt_pas_kernel` allocation-per-call custom kernel, and
  * `tvlqt_inplace_kernel!` preallocated custom Hillis-Steele kernel.
"""
function scan_inplace_scanbang!(
    ws::InplaceWorkspace{Nx, Nu, T, L},
) where {Nx, Nu, T, L}
    scan!(RiccatiPAS._pas_combine_flipped, ws.output, ws.leaves)
    return ws
end

"""
    tvlqt_scanbang!(ws, Q, q, R, r, M, A, B, c) -> (Ps_host, ps_host)

End-to-end PAS Riccati solve using the mutating CUDA scan backend.  The
workspace owns the persistent device input/output buffers and host
read-back buffers; call this repeatedly with the same `ws` to reuse
memory addresses across solver iterations.
"""
function tvlqt_scanbang!(ws::InplaceWorkspace, Q, q, R, r, M, A, B, c)
    update_leaves!(ws, Q, q, R, r, M, A, B, c)
    scan_inplace_scanbang!(ws)
    return extract_PP!(ws)
end

"""
    tvlqt_scanbang_full!(ws, Q, q, R, r, M, A, B, c; Nx, Nu, T)

Convenience wrapper returning `(K, k, P, p)`, matching `tvlqt_sequential`
and `tvlqt_pas_accumulate`.  The scan path itself is allocation-free on
the GPU; gain extraction returns fresh host arrays just like the existing
PAS wrappers.
"""
function tvlqt_scanbang_full!(ws::InplaceWorkspace, Q, q, R, r, M, A, B, c;
                              Nx::Int = size(Q, 2),
                              Nu::Int = size(R, 2),
                              T::Type = eltype(Q))
    Ps, ps = tvlqt_scanbang!(ws, Q, q, R, r, M, A, B, c)
    Ks, ks = extract_gains(Ps, ps, Q, q, R, r, M, A, B, c,
                           Val(Nx), Val(Nu), T)
    return Ks, ks, Ps, ps
end
