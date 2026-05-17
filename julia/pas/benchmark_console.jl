###############################################################################
#  julia/pas/benchmark_console.jl
#
#  Julia counterpart of `python/benchmark_console.py`.
#
#  Sweeps N × (nx, nu) dims for the unconstrained TV-LQR and emits CSV rows
#  between sentinel tags so the same plotting code works on both Julia and
#  Python output.
#
#  Output format:
#      ---BENCHMARK_DATA_START---
#      N,nx_nu,algo,ms
#      40,6,Clarabel,…
#      …
#      ---BENCHMARK_DATA_END---
#
#  Run from the repo root:
#      julia --project julia/pas/benchmark_console.jl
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

const HAS_CUDA = try
    @eval using CUDA
    CUDA.functional()
catch
    false
end

###############################################################################
#  Timing helper: warm-up + n_iter timed backward passes (no rollout)
###############################################################################

function _time_riccati_seq(args, n_iter::Int)
    K, k, _, _ = tvlqt_sequential(args.Q, args.q, args.R, args.r, args.M,
                                   args.A, args.B, args.c)
    t_sum = 0.0
    for _ in 1:n_iter
        t0 = time_ns()
        K, k, _, _ = tvlqt_sequential(args.Q, args.q, args.R, args.r, args.M,
                                       args.A, args.B, args.c)
        t_sum += (time_ns() - t0) * 1e-9
    end
    return t_sum / n_iter * 1e3   # ms
end

function _time_riccati_par(args, n_iter::Int; backend::Symbol = :cpu,
                            sync = () -> nothing)
    K, k, _, _ = tvlqt_pas_accumulate(args.Q, args.q, args.R, args.r, args.M,
                                       args.A, args.B, args.c; backend = backend)
    sync()
    t_sum = 0.0
    for _ in 1:n_iter
        t0 = time_ns()
        K, k, _, _ = tvlqt_pas_accumulate(args.Q, args.q, args.R, args.r,
                                           args.M, args.A, args.B, args.c;
                                           backend = backend)
        sync()
        t_sum += (time_ns() - t0) * 1e-9
    end
    return t_sum / n_iter * 1e3   # ms
end

function _time_riccati_inplace(args, n_iter::Int; sync = () -> nothing)
    Nx = size(args.Q, 2)
    Nu = size(args.R, 2)
    Th = size(args.A, 1)
    # Option A: Float32 halves memory bandwidth vs Float64 (matches Python/JAX default).
    ws = build_workspace(RiccatiElem{Nx, Nu, Float32}, Th)
    # Option B: build leaves once — conversion Float64→Float32 happens inside
    # update_leaves! via SMatrix{Nx,Nx,Float32}(view(...)).  The timed loop then
    # only runs the scan + read-back; no leaf rebuild or host→device copy per call.
    update_leaves!(ws, args.Q, args.q, args.R, args.r, args.M,
                   args.A, args.B, args.c)
    scan_inplace_kernel!(ws)
    extract_PP!(ws)
    sync()
    t_sum = 0.0
    for _ in 1:n_iter
        t0 = time_ns()
        scan_inplace_kernel!(ws)
        extract_PP!(ws)
        sync()
        t_sum += (time_ns() - t0) * 1e-9
    end
    return t_sum / n_iter * 1e3   # ms
end

###############################################################################
#  Main
###############################################################################

function run_benchmark()
    N_list  = [40, 80, 200, 500, 800, 2000, 4000]
    dims    = [(4, 2), (12, 4), (18, 6), (24, 8), (30, 10), (36, 12)]
    n_iter  = 10

    println("\n---BENCHMARK_DATA_START---")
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
            args       = prepare_lqr_riccati_jl(prob)
            total_dim  = nx + nu

            # --- Clarabel ---------------------------------------------------
            try
                _, phases = solve_qp_clarabel_equality_only(
                    prob; n_iter = n_iter, verbose = false)
                ms = phases.repeated_solve_mean * 1e3
                println("$N,$total_dim,Clarabel,$ms")
            catch; end

            # --- Riccati-Seq-CPU -------------------------------------------
            try
                ms = _time_riccati_seq(args, n_iter)
                println("$N,$total_dim,Riccati-Seq-CPU,$ms")
            catch; end

            # --- Riccati-Par-CPU -------------------------------------------
            try
                ms = _time_riccati_par(args, n_iter; backend = :cpu)
                println("$N,$total_dim,Riccati-Par-CPU,$ms")
            catch; end

            # --- GPU rows ---------------------------------------------------
            if HAS_CUDA
                # Riccati-Par-GPU (inplace custom kernel)
                try
                    ms = _time_riccati_inplace(args, n_iter;
                                               sync = CUDA.synchronize)
                    println("$N,$total_dim,Riccati-Par-GPU,$ms")
                catch; end

                # CuDSS modes
                for mode in ("general", "symmetric", "spd_schur")
                    try
                        _, phases = solve_qp_cudss_jl(
                            prob; mode = mode, n_iter = n_iter, verbose = false)
                        ms = (phases.repeated_solve_mean + phases.factorize) * 1e3
                        println("$N,$total_dim,CuDSS-$mode,$ms")
                    catch; end
                end
            end

            flush(stdout)
        end
    end

    println("---BENCHMARK_DATA_END---")
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_benchmark()
end
