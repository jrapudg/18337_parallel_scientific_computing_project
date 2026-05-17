###############################################################################
#  julia/pas/benchmark_console_horizon_constrained.jl
#
#  Julia counterpart of `python/benchmark_console_horizon_constrained.py`.
#
#  Sweeps horizon N at fixed (nx, nu) pairs for the equality-constrained
#  TV-LQR (nc=1).
#
#  Output format:
#      ---BENCHMARK_HORIZON_CONSTRAINED_START---
#      N,nx_nu,algo,ms
#      …
#      ---BENCHMARK_HORIZON_CONSTRAINED_END---
#
#  Run from the repo root:
#      julia --project julia/pas/benchmark_console_horizon_constrained.jl
###############################################################################

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))

using LinearAlgebra
using SparseArrays
using Random
using Printf

include(joinpath(@__DIR__, "riccati_pas.jl"))
using .RiccatiPAS

include(joinpath(@__DIR__, "riccati_pas_inplace.jl"))
include(joinpath(@__DIR__, "..", "random_linear_system.jl"))
include(joinpath(@__DIR__, "kkt_riccati_solve.jl"))
include(joinpath(@__DIR__, "kkt_constrained_solve.jl"))

const HAS_CUDA = try
    @eval using CUDA
    CUDA.functional()
catch
    false
end

###############################################################################
#  Timing helpers
###############################################################################

function _time_con_seq(args, n_iter::Int)
    tvlqt_constrained_sequential(
        args.Q, args.q, args.R, args.r, args.M,
        args.A, args.B, args.c,
        args.hx, args.hu, args.h_bar)
    t_sum = 0.0
    for _ in 1:n_iter
        t0 = time_ns()
        tvlqt_constrained_sequential(
            args.Q, args.q, args.R, args.r, args.M,
            args.A, args.B, args.c,
            args.hx, args.hu, args.h_bar)
        t_sum += (time_ns() - t0) * 1e-9
    end
    return t_sum / n_iter * 1e3
end

function _time_con_par(args, n_iter::Int; backend::Symbol = :cpu,
                       sync = () -> nothing)
    tvlqt_constrained_pas_accumulate(
        args.Q, args.q, args.R, args.r, args.M,
        args.A, args.B, args.c,
        args.hx, args.hu, args.h_bar; backend = backend)
    sync()
    t_sum = 0.0
    for _ in 1:n_iter
        t0 = time_ns()
        tvlqt_constrained_pas_accumulate(
            args.Q, args.q, args.R, args.r, args.M,
            args.A, args.B, args.c,
            args.hx, args.hu, args.h_bar; backend = backend)
        sync()
        t_sum += (time_ns() - t0) * 1e-9
    end
    return t_sum / n_iter * 1e3
end

###############################################################################
#  Main
###############################################################################

function run_horizon_benchmark()
    N_list = [40, 80, 200, 500, 800, 2000, 10000, 40000]
    dims   = [(4, 2), (12, 4)]
    nc     = 1
    n_iter = 10

    println("\n---BENCHMARK_HORIZON_CONSTRAINED_START---")
    println("N,nx_nu,algo,ms")
    flush(stdout)

    for N in N_list
        for (nx, nu) in dims
            local prob
            try
                prob = create_random_linear_system(nx = nx, nu = nu, N = N)
            catch
                continue
            end
            args      = prepare_constrained_lqr_jl(prob; nc = nc)
            total_dim = nx + nu

            kkt = nothing
            try
                kkt = build_constrained_kkt_jl(
                    args.Q, args.q, args.R, args.r,
                    args.A, args.B, args.c, Vector{Float64}(prob.x0),
                    args.hx, args.hu, args.h_bar)
            catch; end

            # --- Clarabel ---------------------------------------------------
            if kkt !== nothing
                try
                    _, phases = solve_constrained_qp_clarabel_jl(
                        kkt; n_iter = n_iter, verbose = false)
                    ms = phases.repeated_solve_mean * 1e3
                    println("$N,$total_dim,Clarabel,$ms")
                catch; end
            end

            # --- Riccati-Seq-CPU -------------------------------------------
            try
                ms = _time_con_seq(args, n_iter)
                println("$N,$total_dim,Riccati-Seq-CPU,$ms")
            catch; end

            # --- Riccati-Par-CPU -------------------------------------------
            try
                ms = _time_con_par(args, n_iter; backend = :cpu)
                println("$N,$total_dim,Riccati-Par-CPU,$ms")
            catch; end

            # --- GPU rows ---------------------------------------------------
            if HAS_CUDA
                try
                    ms = _time_con_par(args, n_iter;
                                       backend = :cuda, sync = CUDA.synchronize)
                    println("$N,$total_dim,Riccati-Par-GPU,$ms")
                catch; end

                if kkt !== nothing
                    for mode in ("general", "symmetric", "spd_schur")
                        try
                            _, phases = solve_constrained_qp_cudss_jl(
                                kkt; mode = mode, n_iter = n_iter, verbose = false)
                            ms = (phases.repeated_solve_mean + phases.factorize) * 1e3
                            println("$N,$total_dim,CuDSS-$mode,$ms")
                        catch; end
                    end
                end
            end

            flush(stdout)
        end
    end

    println("---BENCHMARK_HORIZON_CONSTRAINED_END---")
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_horizon_benchmark()
end
