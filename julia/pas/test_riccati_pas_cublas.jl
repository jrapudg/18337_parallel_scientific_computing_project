###############################################################################
#  test_riccati_pas_cublas.jl
#
#  Diagnostic tests for riccati_pas_cublas.jl, structured in layers:
#
#    Layer 1 — leaf filling:   update_leaves_cublas! matches RiccatiPAS.build_leaves
#    Layer 2 — one ⊕ pass:     a single Hillis-Steele pass matches CPU
#    Layer 3 — full solve:     tvlqt_cublas! matches tvlqt_pas_accumulate(:cpu)
#    Layer 4 — buffer reuse:   repeated calls give identical results
#
#  Run from the repo root:
#      julia --project julia/pas/test_riccati_pas_cublas.jl
###############################################################################

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))

using LinearAlgebra
using Random
using StaticArrays
using Test
using Printf

include("riccati_pas.jl");  using .RiccatiPAS
include("riccati_pas_inplace.jl")
include("riccati_pas_cublas.jl")

const HAS_CUDA = try
    @eval using CUDA
    CUDA.functional()
catch
    false
end

if !HAS_CUDA
    @info "CUDA not functional — skipping cuBLAS tests"
    exit(0)
end

###############################################################################
#  Helpers
###############################################################################

function random_lqt(; Nx, Nu, Thorizon, T=Float64, seed=0)
    rng = MersenneTwister(seed)
    Q = Array{T}(undef, Thorizon+1, Nx, Nx)
    q = Array{T}(undef, Thorizon+1, Nx)
    R = Array{T}(undef, Thorizon, Nu, Nu)
    r = Array{T}(undef, Thorizon, Nu)
    M = Array{T}(undef, Thorizon, Nx, Nu)
    A = Array{T}(undef, Thorizon, Nx, Nx)
    B = Array{T}(undef, Thorizon, Nx, Nu)
    c = Array{T}(undef, Thorizon, Nx)
    for k in 1:Thorizon+1
        S = randn(rng, Nx, Nx); Q[k,:,:] .= S'S + 0.1I; q[k,:] .= randn(rng, Nx)
    end
    for k in 1:Thorizon
        Su = randn(rng, Nu, Nu); R[k,:,:] .= Su'Su + 0.5I; r[k,:] .= randn(rng, Nu)
        M[k,:,:] .= 0.01 .* randn(rng, Nx, Nu)
        A[k,:,:] .= 0.9  .* randn(rng, Nx, Nx) ./ sqrt(Nx)
        B[k,:,:] .= randn(rng, Nx, Nu) ./ sqrt(Nx)
        c[k,:]   .= 0.01 .* randn(rng, Nx)
    end
    (Q=Q, q=q, R=R, r=r, M=M, A=A, B=B, c=c)
end

maxerr(a, b) = maximum(abs.(a .- b))

###############################################################################
#  Layer 1: leaf filling
#
#  build_leaves returns elems where:
#    elems[1..T]   = leaf at time step 1..T
#    elems[T+1]    = terminal element
#
#  The cuBLAS workspace fills in REVERSED order:
#    slot 1        = terminal  (= elems[n])
#    slot s (s>1)  = time step T+2-s  (= elems[T+2-s])
#
#  So: ws.dA[1][:,:,slot] should match Matrix(elems[n+1-slot].A)
###############################################################################

@testset "Layer 1 — leaf filling matches CPU build_leaves" begin
    Nx, Nu, T_h = 4, 2, 8
    lqt = random_lqt(; Nx, Nu, Thorizon=T_h, seed=1)

    cpu_leaves = RiccatiPAS.build_leaves(
        lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c,
        Val(Nx), Val(Nu), Float64)

    ws = build_cublas_workspace(Nx, Nu, Float64, T_h)
    update_leaves_cublas!(ws, lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)
    CUDA.synchronize()

    dA_h = Array(ws.dA[1])   # [Nx, Nx, n]
    dc_h = Array(ws.dc[1])   # [Nx, n]
    dC_h = Array(ws.dC[1])
    dp_h = Array(ws.dp[1])
    dP_h = Array(ws.dP[1])

    n = T_h + 1
    # slot s in cuBLAS ↔ elems[n+1-s] in cpu_leaves
    for slot in 1:n
        leaf = cpu_leaves[n + 1 - slot]   # slot 1→elems[n]=terminal, slot n→elems[1]=time1

        @testset "slot $slot A" begin
            @test isapprox(dA_h[:,:,slot], Matrix(leaf.A); atol=1e-12)
        end
        @testset "slot $slot c" begin
            @test isapprox(dc_h[:,slot], Vector(leaf.c); atol=1e-12)
        end
        @testset "slot $slot C" begin
            @test isapprox(dC_h[:,:,slot], Matrix(leaf.C); atol=1e-10)
        end
        @testset "slot $slot p" begin
            @test isapprox(dp_h[:,slot], Vector(leaf.p); atol=1e-12)
        end
        @testset "slot $slot P" begin
            @test isapprox(dP_h[:,:,slot], Matrix(leaf.P); atol=1e-10)
        end
    end
end

###############################################################################
#  Layer 2: single ⊕ pass
#
#  GPU pass d=1 on reversed leaves: dst[b] = src[b] ⊕ src[b-1] for b > 1.
#  CPU reference: run same pass on reversed cpu_leaves.
###############################################################################

@testset "Layer 2 — one scan pass matches CPU" begin
    Nx, Nu, T_h = 4, 2, 8
    lqt = random_lqt(; Nx, Nu, Thorizon=T_h, seed=2)

    cpu_leaves = RiccatiPAS.build_leaves(
        lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c,
        Val(Nx), Val(Nu), Float64)

    n = T_h + 1
    # Reverse cpu_leaves to match cuBLAS layout (slot 1 = terminal)
    cpu_rev = reverse(cpu_leaves)   # cpu_rev[1]=terminal, cpu_rev[n]=time1

    # Run one Hillis-Steele pass (d=1) on reversed leaves
    cpu_after_pass1 = Vector{typeof(cpu_rev[1])}(undef, n)
    for b in 1:n
        cpu_after_pass1[b] = (b > 1) ? (cpu_rev[b] ⊕ cpu_rev[b-1]) : cpu_rev[b]
    end

    # GPU: fill leaves then run one cuBLAS pass (d=1)
    ws = build_cublas_workspace(Nx, Nu, Float64, T_h)
    update_leaves_cublas!(ws, lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)

    Kr_buf = CUDA.zeros(Float64, Nx, Nx, n)
    Kl_buf = CUDA.zeros(Float64, Nx, Nx, n)
    tmp1   = CUDA.zeros(Float64, Nx, Nx, n)
    tmp2   = CUDA.zeros(Float64, Nx, Nx, n)

    _pas_pass_cublas!(
        ws.dA[2], ws.dc[2], ws.dC[2], ws.dp[2], ws.dP[2],
        ws.dA[1], ws.dc[1], ws.dC[1], ws.dp[1], ws.dP[1],
        1, n, Nx, Kr_buf, Kl_buf, tmp1, tmp2,
    )
    CUDA.synchronize()

    gpu_A = Array(ws.dA[2]);  gpu_c = Array(ws.dc[2])
    gpu_C = Array(ws.dC[2]);  gpu_p = Array(ws.dp[2])
    gpu_P = Array(ws.dP[2])

    for b in 1:n
        ref = cpu_after_pass1[b]
        @testset "pass1 b=$b A" begin
            @test isapprox(gpu_A[:,:,b], Matrix(ref.A); atol=1e-10)
        end
        @testset "pass1 b=$b C" begin
            @test isapprox(gpu_C[:,:,b], Matrix(ref.C); atol=1e-10)
        end
        @testset "pass1 b=$b P" begin
            @test isapprox(gpu_P[:,:,b], Matrix(ref.P); atol=1e-10)
        end
        @testset "pass1 b=$b c" begin
            @test isapprox(gpu_c[:,b], Vector(ref.c); atol=1e-10)
        end
        @testset "pass1 b=$b p" begin
            @test isapprox(gpu_p[:,b], Vector(ref.p); atol=1e-10)
        end
    end
end

###############################################################################
#  Layer 3: full solve vs CPU reference
###############################################################################

@testset "Layer 3 — full solve matches CPU PAS (Nx=4, N=8)" begin
    Nx, Nu, T_h = 4, 2, 8
    lqt = random_lqt(; Nx, Nu, Thorizon=T_h, seed=3)

    _, _, P_cpu, p_cpu = tvlqt_pas_accumulate(
        lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c;
        Nx, Nu, backend=:cpu)

    ws = build_cublas_workspace(Nx, Nu, Float64, T_h)
    P_gpu, p_gpu = tvlqt_cublas!(ws,
        lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)

    @printf("  Nx=4, N=8  P maxerr = %.3e\n", maxerr(P_cpu, P_gpu))
    @printf("  Nx=4, N=8  p maxerr = %.3e\n", maxerr(p_cpu, p_gpu))
    @test isapprox(P_cpu, P_gpu; atol=1e-8, rtol=1e-6)
    @test isapprox(p_cpu, p_gpu; atol=1e-8, rtol=1e-6)
end

@testset "Layer 3 — full solve matches CPU PAS (Nx=8, N=32)" begin
    Nx, Nu, T_h = 8, 4, 32
    lqt = random_lqt(; Nx, Nu, Thorizon=T_h, seed=4)

    _, _, P_cpu, p_cpu = tvlqt_pas_accumulate(
        lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c;
        Nx, Nu, backend=:cpu)

    ws = build_cublas_workspace(Nx, Nu, Float64, T_h)
    P_gpu, p_gpu = tvlqt_cublas!(ws,
        lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)

    @printf("  Nx=8, N=32  P maxerr = %.3e\n", maxerr(P_cpu, P_gpu))
    @printf("  Nx=8, N=32  p maxerr = %.3e\n", maxerr(p_cpu, p_gpu))
    @test isapprox(P_cpu, P_gpu; atol=1e-8, rtol=1e-6)
    @test isapprox(p_cpu, p_gpu; atol=1e-8, rtol=1e-6)
end

###############################################################################
#  Layer 4: buffer reuse stability
###############################################################################

@testset "Layer 4 — buffer reuse gives bit-identical results" begin
    Nx, Nu, T_h = 4, 2, 16
    lqt  = random_lqt(; Nx, Nu, Thorizon=T_h, seed=5)
    lqt2 = random_lqt(; Nx, Nu, Thorizon=T_h, seed=99)

    ws = build_cublas_workspace(Nx, Nu, Float64, T_h)
    P0, p0 = tvlqt_cublas!(ws,
        lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)
    P0c, p0c = copy(P0), copy(p0)

    for _ in 1:4
        P_k, p_k = tvlqt_cublas!(ws,
            lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)
        @test P_k == P0c
        @test p_k == p0c
    end

    # Solve a different problem, then return to original — must still match
    tvlqt_cublas!(ws, lqt2.Q, lqt2.q, lqt2.R, lqt2.r,
                       lqt2.M, lqt2.A, lqt2.B, lqt2.c)
    P_back, p_back = tvlqt_cublas!(ws,
        lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)
    @test P_back == P0c
    @test p_back == p0c
end
