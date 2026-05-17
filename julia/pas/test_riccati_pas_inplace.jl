###############################################################################
#  test_riccati_pas_inplace.jl
#
#  Tests for the pre-allocated, in-place PAS Riccati solver in
#  `riccati_pas_inplace.jl`.
#
#  Three things we verify:
#
#    (1) `tvlqt_inplace_kernel!` matches `tvlqt_pas_accumulate(:cpu)` to
#        ~1e-8 on `(P, p)` -- correctness of the in-place double-buffered
#        Hillis-Steele path.
#
#    (2) Buffer-reuse stability: invoking the solver N times on the same
#        workspace yields bit-identical results across calls (no buffer
#        contamination, no aliasing bug).
#
#    (3) `tvlqt_inplace_cuda!` (the `CUDA.scan!` / `CUDA.accumulate!`
#        path) -- annotated `@test_broken` because GPUArrays' segmented
#        scan empirically reorders operands in a way that's incorrect
#        for our non-commutative `⊕`.  When/if upstream fixes this, the
#        annotation will flip green automatically and we promote it to
#        `@test`.
#
#  A benchmark loop at the end demonstrates buffer reuse for `nx = 60`
#  (the high-dim regime where allocation jitter dominates).  Guarded on
#  `BenchmarkTools` availability.
#
#  Run from the repo root:
#      julia --project julia/pas/test_riccati_pas_inplace.jl
###############################################################################

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))

using LinearAlgebra
using Random
using StaticArrays
using Test
using Printf

include("riccati_pas.jl")
using .RiccatiPAS

include("riccati_pas_inplace.jl")

# CUDA is required for any of the in-place GPU paths.
const HAS_CUDA = try
    @eval using CUDA
    CUDA.functional()
catch
    false
end

###############################################################################
#  Random LQT instance generator (mirrors test_riccati_pas.jl)
###############################################################################

function random_lqt(; Nx::Int = 4, Nu::Int = 2, Thorizon::Int = 32,
                    T::Type = Float64, seed = 0)
    rng = MersenneTwister(seed)

    Q = Array{T}(undef, Thorizon + 1, Nx, Nx)
    q = Array{T}(undef, Thorizon + 1, Nx)
    R = Array{T}(undef, Thorizon, Nu, Nu)
    r = Array{T}(undef, Thorizon, Nu)
    M = Array{T}(undef, Thorizon, Nx, Nu)
    A = Array{T}(undef, Thorizon, Nx, Nx)
    B = Array{T}(undef, Thorizon, Nx, Nu)
    c = Array{T}(undef, Thorizon, Nx)

    for k in 1:Thorizon + 1
        S = T.(randn(rng, Nx, Nx))
        Qk = S' * S + T(0.1) * I
        Q[k, :, :] .= Qk
        q[k, :]    .= T.(randn(rng, Nx))
    end
    for k in 1:Thorizon
        Su = T.(randn(rng, Nu, Nu))
        Rk = Su' * Su + T(0.5) * I
        R[k, :, :] .= Rk
        r[k, :]    .= T.(randn(rng, Nu))
        M[k, :, :] .= T(0.01) .* T.(randn(rng, Nx, Nu))
        A[k, :, :] .= T(0.9)  .* T.(randn(rng, Nx, Nx)) ./ sqrt(T(Nx))
        B[k, :, :] .= T.(randn(rng, Nx, Nu)) ./ sqrt(T(Nx))
        c[k, :]    .= T(0.01) .* T.(randn(rng, Nx))
    end
    return (Q = Q, q = q, R = R, r = r, M = M, A = A, B = B, c = c)
end

###############################################################################
#  Tests
###############################################################################

if !HAS_CUDA
    @info "CUDA not functional -- skipping in-place GPU tests"
else

@testset "Inplace kernel == CPU PAS" begin
    Nx, Nu, Thorizon = 4, 2, 32
    lqt = random_lqt(; Nx = Nx, Nu = Nu, Thorizon = Thorizon, seed = 42)

    # Reference: existing CPU PAS (already cross-checked vs sequential).
    _, _, P_cpu, p_cpu = tvlqt_pas_accumulate(
        lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c;
        Nx = Nx, Nu = Nu, backend = :cpu,
    )

    # In-place, double-buffered kernel.
    ws = build_workspace(RiccatiElem{Nx, Nu, Float64}, Thorizon)
    P_ip, p_ip = tvlqt_inplace_kernel!(ws,
        lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)

    @test isapprox(P_cpu, P_ip; atol = 1e-8, rtol = 1e-6)
    @test isapprox(p_cpu, p_ip; atol = 1e-8, rtol = 1e-6)
end

@testset "Buffer-reuse stability (kernel)" begin
    Nx, Nu, Thorizon = 4, 2, 32
    lqt = random_lqt(; Nx = Nx, Nu = Nu, Thorizon = Thorizon, seed = 123)

    ws = build_workspace(RiccatiElem{Nx, Nu, Float64}, Thorizon)

    P0, p0 = tvlqt_inplace_kernel!(ws,
        lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)
    # Snapshot (extract_PP! reuses Ps_host / ps_host across calls, so we
    # need to deep-copy to compare against later iterations).
    P0c, p0c = copy(P0), copy(p0)

    # Re-solve the same problem 5 more times on the same workspace.
    for _ in 1:5
        P_k, p_k = tvlqt_inplace_kernel!(ws,
            lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)
        @test P_k == P0c
        @test p_k == p0c
    end

    # Now solve a DIFFERENT problem on the same workspace, then return to
    # the original problem.  Result must match the original snapshot
    # bit-for-bit (no contamination from intervening solve).
    lqt2 = random_lqt(; Nx = Nx, Nu = Nu, Thorizon = Thorizon, seed = 999)
    tvlqt_inplace_kernel!(ws,
        lqt2.Q, lqt2.q, lqt2.R, lqt2.r, lqt2.M, lqt2.A, lqt2.B, lqt2.c)

    P_back, p_back = tvlqt_inplace_kernel!(ws,
        lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)
    @test P_back == P0c
    @test p_back == p0c
end

@testset "Inplace Blelloch scan path" begin
    # scan_inplace_cuda! now uses a global-memory Blelloch (work-efficient)
    # scan that correctly handles non-commutative ⊕ and has no shared-memory
    # size constraint.  Results must match the CPU reference.
    Nx, Nu, Thorizon = 4, 2, 32
    lqt = random_lqt(; Nx = Nx, Nu = Nu, Thorizon = Thorizon, seed = 7)

    _, _, P_cpu, p_cpu = tvlqt_pas_accumulate(
        lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c;
        Nx = Nx, Nu = Nu, backend = :cpu,
    )

    ws = build_workspace(RiccatiElem{Nx, Nu, Float64}, Thorizon)
    P_sc, p_sc = tvlqt_inplace_cuda!(ws,
        lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)

    @test isapprox(P_cpu, P_sc; atol = 1e-6, rtol = 1e-5)
    @test isapprox(p_cpu, p_sc; atol = 1e-6, rtol = 1e-5)
end

end  # if HAS_CUDA

###############################################################################
#  Benchmark: pre-allocated buffer reuse
#
#  Demonstrates the throughput payoff of pre-allocation by comparing:
#    (a) `tvlqt_inplace_kernel!` (workspace built once, reused N times)
#    (b) `tvlqt_pas_kernel`     (existing path, allocates per call)
#    (c) `tvlqt_inplace_cuda!`  (CUDA.accumulate! in-place path)
#
#  NOTE on Nx limit: StaticArrays generates fully-unrolled code for SMatrix
#  arithmetic.  For Nx ≳ 12 the resulting LLVM IR for a single ⊕ call
#  (which does five Nx×Nx matrix multiplies plus a linear solve) becomes
#  large enough to stall or OOM the CUDA compiler.  Nx = 8 is the largest
#  size that compiles in a few seconds on typical hardware.
#
#  All three solve the same problem; we report mean wall-clock per solve.
#  No `@test` here -- this is a perf diagnostic only.
###############################################################################

if HAS_CUDA && (try @eval using BenchmarkTools; true catch _; false end)

    try
    Base.include_string(@__MODULE__, raw"""
        let
            Nx_b, Nu_b, T_b = 8, 4, 100
            lqt_b = random_lqt(; Nx = Nx_b, Nu = Nu_b, Thorizon = T_b, seed = 13)

            println("\n=== In-place benchmark: Nx=$Nx_b Nu=$Nu_b T=$T_b ===")

            ws_b = build_workspace(RiccatiElem{Nx_b, Nu_b, Float64}, T_b)

            # Warm up so first-call compilation cost doesn't pollute timings.
            tvlqt_inplace_kernel!(ws_b, lqt_b.Q, lqt_b.q, lqt_b.R, lqt_b.r,
                                        lqt_b.M, lqt_b.A, lqt_b.B, lqt_b.c)
            CUDA.synchronize()

            print("inplace kernel (reused buf)   : ")
            @btime begin
                tvlqt_inplace_kernel!($ws_b, $lqt_b.Q, $lqt_b.q, $lqt_b.R,
                                              $lqt_b.r, $lqt_b.M, $lqt_b.A,
                                              $lqt_b.B, $lqt_b.c)
                CUDA.synchronize()
            end

            print("alloc-per-call kernel         : ")
            @btime begin
                tvlqt_pas_kernel($lqt_b.Q, $lqt_b.q, $lqt_b.R, $lqt_b.r,
                                 $lqt_b.M, $lqt_b.A, $lqt_b.B, $lqt_b.c;
                                 Nx = $Nx_b, Nu = $Nu_b)
                CUDA.synchronize()
            end

            # Run the Blelloch scan path for throughput comparison.
            tvlqt_inplace_cuda!(ws_b, lqt_b.Q, lqt_b.q, lqt_b.R, lqt_b.r,
                                       lqt_b.M, lqt_b.A, lqt_b.B, lqt_b.c)
            CUDA.synchronize()
            print("inplace Blelloch scan         : ")
            @btime begin
                tvlqt_inplace_cuda!($ws_b, $lqt_b.Q, $lqt_b.q, $lqt_b.R,
                                            $lqt_b.r, $lqt_b.M, $lqt_b.A,
                                            $lqt_b.B, $lqt_b.c)
                CUDA.synchronize()
            end
        end
    """)
    catch e
        @warn "In-place benchmark skipped: $(sprint(showerror, e))"
    end
else
    @info "Skipping in-place benchmark (no CUDA or no BenchmarkTools)"
end
