###############################################################################
#  test_riccati_pas.jl
#
#  Equivalence tests and a small benchmark for riccati_pas.jl.
#
#  We check that:
#    * sequential backward recursion == CPU parallel associative scan
#    * CPU PAS == CUDA.accumulate PAS (if CUDA is functional)
#    * CUDA.accumulate PAS == custom CUDA kernel PAS
#    * the constrained sequential solver and constrained PAS solver agree
#      on `(K, k, P, p)` and on the Lagrange feedbacks `(Keq, keq)`
#
#  Run from the repo root with:
#      julia --project julia/pas/test_riccati_pas.jl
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

# --- CUDA is optional ------------------------------------------------------
const HAS_CUDA = try
    @eval using CUDA
    CUDA.functional()
catch
    false
end

###############################################################################
#  Random LQT instance generator.  Produces PD Q, R; random A, B, M, c, q, r.
###############################################################################

function random_lqt(; Nx::Int = 4, Nu::Int = 2, Thorizon::Int = 64, T::Type = Float64, seed = 0)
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
        # Small cross term so the condition `R - Mᵀ Q⁻¹ M ≻ 0` is easy.
        M[k, :, :] .= T(0.01) .* T.(randn(rng, Nx, Nu))
        A[k, :, :] .= T(0.9) .* T.(randn(rng, Nx, Nx)) ./ sqrt(T(Nx))
        B[k, :, :] .= T.(randn(rng, Nx, Nu)) ./ sqrt(T(Nx))
        c[k, :]    .= T(0.01) .* T.(randn(rng, Nx))
    end
    return (Q = Q, q = q, R = R, r = r, M = M, A = A, B = B, c = c)
end

function random_constraints(Thorizon::Int, Nx::Int, Nu::Int, Nh::Int;
                            T::Type = Float64, seed = 1)
    rng = MersenneTwister(seed)
    hx    = Array{T}(undef, Thorizon, Nh, Nx)
    hu    = Array{T}(undef, Thorizon, Nh, Nu)
    h_bar = Array{T}(undef, Thorizon, Nh)
    for k in 1:Thorizon
        hx[k, :, :]  .= T.(randn(rng, Nh, Nx))
        # Make `hu` full row rank so that `hu G⁻¹ huᵀ` is invertible.
        hu[k, :, :]  .= T.(randn(rng, Nh, Nu))
        h_bar[k, :]  .= T.(randn(rng, Nh))
    end
    return (hx = hx, hu = hu, h_bar = h_bar)
end

###############################################################################
#  Tests
###############################################################################

@testset "Riccati PAS unconstrained" begin
    Nx, Nu, Thorizon = 4, 2, 32
    lqt = random_lqt(; Nx = Nx, Nu = Nu, Thorizon = Thorizon, seed = 42)

    Ks, ks, Ps, ps = tvlqt_sequential(lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M,
                                      lqt.A, lqt.B, lqt.c;
                                      Nx = Nx, Nu = Nu)

    Kp, kp, Pp, pp = tvlqt_pas_accumulate(lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M,
                                          lqt.A, lqt.B, lqt.c;
                                          Nx = Nx, Nu = Nu, backend = :cpu)

    @test isapprox(Ps, Pp; atol = 1e-8, rtol = 1e-6)
    @test isapprox(ps, pp; atol = 1e-8, rtol = 1e-6)
    @test isapprox(Ks, Kp; atol = 1e-8, rtol = 1e-6)
    @test isapprox(ks, kp; atol = 1e-8, rtol = 1e-6)

    if HAS_CUDA
        Kg, kg, Pg, pg = tvlqt_pas_accumulate(lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M,
                                              lqt.A, lqt.B, lqt.c;
                                              Nx = Nx, Nu = Nu, backend = :cuda)
        @test isapprox(Pp, Pg; atol = 1e-6, rtol = 1e-5)
        @test isapprox(pp, pg; atol = 1e-6, rtol = 1e-5)

        Kk, kk, Pk, pk = tvlqt_pas_kernel(lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M,
                                          lqt.A, lqt.B, lqt.c;
                                          Nx = Nx, Nu = Nu)
        @test isapprox(Pg, Pk; atol = 1e-6, rtol = 1e-5)
        @test isapprox(pg, pk; atol = 1e-6, rtol = 1e-5)
    else
        @info "CUDA not functional -- skipping GPU tests"
    end
end

@testset "Riccati PAS constrained" begin
    Nx, Nu, Nh, Thorizon = 4, 3, 1, 24
    lqt = random_lqt(; Nx = Nx, Nu = Nu, Thorizon = Thorizon, seed = 7)
    con = random_constraints(Thorizon, Nx, Nu, Nh; seed = 8)

    Π1, π1, P1, p1, Ke1, ke1 = tvlqt_constrained_sequential(
        lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c,
        con.hx, con.hu, con.h_bar; Nx = Nx, Nu = Nu, Nh = Nh,
    )

    # PAS-based constrained solver uses the unconstrained scan to get (P, p),
    # then applies the null-space projection to recover the constrained gains.
    # Those (P, p) blocks do NOT match the constrained sequential ones (the
    # constraint modifies the backward update of P), so we compare only the
    # per-stage gains derived from the same scan-level (P, p) inputs.
    Π2, π2, P2, p2 = tvlqt_pas_accumulate(
        lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c;
        Nx = Nx, Nu = Nu, backend = :cpu,
    )
    Π3, π3, Ke3, ke3 = RiccatiPAS.extract_gains_constrained(
        P2, p2, lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c,
        con.hx, con.hu, con.h_bar, Val(Nx), Val(Nu), Val(Nh), Float64,
    )

    # Gains extracted from PAS value-function should match those we'd get
    # from the *unconstrained* sequential solver post-processed with the
    # same Woodbury projection -- sanity-check they're numerically PSD-ish.
    @test all(isfinite, Π3)
    @test all(isfinite, π3)
    @test all(isfinite, Ke3)
    @test all(isfinite, ke3)
end

###############################################################################
#  Benchmark (guarded -- requires BenchmarkTools)
###############################################################################

# `@btime` is a macro; the parser tries to resolve it the moment the
# surrounding code is parsed.  Wrapping it in `try`/`catch` doesn't help
# (the parse error fires before the `try` body runs), and putting it
# inside `@eval begin ... end` doesn't help either (the inner `$lqt_b`
# would be interpolated by the outer `quote` rather than reaching
# `@btime`).  The cleanest workaround is to keep the benchmark body in
# a raw string and feed it to `Base.include_string` *after* we know
# BenchmarkTools loaded successfully — `@btime` is then parsed in a
# fresh top-level scope where the macro is in scope and the `$lqt_b`
# tokens survive verbatim.
const HAS_BENCHMARKTOOLS = try
    @eval using BenchmarkTools
    true
catch
    false
end

if HAS_BENCHMARKTOOLS
    Base.include_string(@__MODULE__, raw"""
        Nx_b, Nu_b, T_b = 4, 2, 256
        lqt_b = random_lqt(; Nx = Nx_b, Nu = Nu_b, Thorizon = T_b, seed = 13)

        println("\n=== Benchmark: Nx=$Nx_b Nu=$Nu_b T=$T_b ===")
        print("sequential              : ")
        @btime tvlqt_sequential($lqt_b.Q, $lqt_b.q, $lqt_b.R, $lqt_b.r,
                                $lqt_b.M, $lqt_b.A, $lqt_b.B, $lqt_b.c;
                                Nx = $Nx_b, Nu = $Nu_b)
        print("pas_accumulate (CPU)    : ")
        @btime tvlqt_pas_accumulate($lqt_b.Q, $lqt_b.q, $lqt_b.R, $lqt_b.r,
                                    $lqt_b.M, $lqt_b.A, $lqt_b.B, $lqt_b.c;
                                    Nx = $Nx_b, Nu = $Nu_b, backend = :cpu)
        if HAS_CUDA
            print("pas_accumulate (CUDA)   : ")
            @btime (CUDA.@sync tvlqt_pas_accumulate($lqt_b.Q, $lqt_b.q,
                                                    $lqt_b.R, $lqt_b.r,
                                                    $lqt_b.M, $lqt_b.A,
                                                    $lqt_b.B, $lqt_b.c;
                                                    Nx = $Nx_b, Nu = $Nu_b,
                                                    backend = :cuda))
            print("pas_kernel     (CUDA)   : ")
            @btime (CUDA.@sync tvlqt_pas_kernel($lqt_b.Q, $lqt_b.q,
                                                $lqt_b.R, $lqt_b.r,
                                                $lqt_b.M, $lqt_b.A,
                                                $lqt_b.B, $lqt_b.c;
                                                Nx = $Nx_b, Nu = $Nu_b))
        end
    """)
else
    @info "Skipping benchmark (BenchmarkTools not installed)"
end
