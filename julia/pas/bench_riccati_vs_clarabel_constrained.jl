###############################################################################
#  julia/pas/bench_riccati_vs_clarabel_constrained.jl
#
#  Julia counterpart of `python/bench_riccati_cpu_gpu_constrained.py`.
#
#  Benchmarks the constrained TV-LQR solvers with equality constraints
#  C x + D u + d = 0 at each time step.
#
#  Backends:
#    cpu / sequential    -- tvlqt_constrained_sequential
#    cpu / parallel      -- tvlqt_constrained_pas_accumulate (:cpu)
#    gpu / parallel      -- tvlqt_constrained_pas_accumulate (:cuda)
#    clarabel            -- Clarabel.jl reference
#    cudss / {general, symmetric, spd_schur}
#
#  Run from the repo root:
#    julia --project julia/pas/bench_riccati_vs_clarabel_constrained.jl \
#          --nx 12 --nu 4 --N 200 --nc 1 --n-iter 20
#
#  CLI:
#    --nx <int>        state dim (must be even; default 10)
#    --nu <int>        input dim (default 3)
#    --N  <int>        horizon   (default 20)
#    --nc <int>        equality constraints per step (default 1)
#    --density <f>     A,B sparsity (default 1.0)
#    --seed <int>      RNG seed (default 1)
#    --n-iter <int>    timed repetitions (default 20)
#    --no-cpu          skip CPU Riccati rows
#    --no-gpu          skip GPU rows
#    --no-clarabel     skip Clarabel reference
#    --no-cudss        skip CuDSS rows
#    --quiet           silence per-run banners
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
#  CLI
###############################################################################

mutable struct BenchOpts
    nx::Int; nu::Int; N::Int; nc::Int
    density::Float64; seed::Int; n_iter::Int
    no_cpu::Bool; no_gpu::Bool; no_clarabel::Bool; no_cudss::Bool; quiet::Bool
end
BenchOpts() = BenchOpts(10, 3, 20, 1, 1.0, 1, 20, false, false, false, false, false)

function parse_args(argv)
    o = BenchOpts()
    i = 1
    while i <= length(argv)
        a = argv[i]
        nv(n) = (i + 1 > length(argv) && error("missing value for $n"); argv[i + 1])
        if     a == "--nx";       o.nx       = parse(Int,     nv(a)); i += 2
        elseif a == "--nu";       o.nu       = parse(Int,     nv(a)); i += 2
        elseif a == "--N";        o.N        = parse(Int,     nv(a)); i += 2
        elseif a == "--nc";       o.nc       = parse(Int,     nv(a)); i += 2
        elseif a == "--density";  o.density  = parse(Float64, nv(a)); i += 2
        elseif a == "--seed";     o.seed     = parse(Int,     nv(a)); i += 2
        elseif a == "--n-iter";   o.n_iter   = parse(Int,     nv(a)); i += 2
        elseif a == "--no-cpu";   o.no_cpu   = true; i += 1
        elseif a == "--no-gpu";   o.no_gpu   = true; i += 1
        elseif a == "--no-clarabel"; o.no_clarabel = true; i += 1
        elseif a == "--no-cudss";    o.no_cudss    = true; i += 1
        elseif a == "--quiet";       o.quiet       = true; i += 1
        elseif a in ("-h", "--help")
            println("""
            usage: julia --project julia/pas/bench_riccati_vs_clarabel_constrained.jl [opts]
              --nx <int>      state dim (must be even; default 10)
              --nu <int>      input dim (default 3)
              --N  <int>      horizon (default 20)
              --nc <int>      equality constraints per step (default 1)
              --n-iter <int>  timed repetitions (default 20)
              --no-cpu  --no-gpu  --no-clarabel  --no-cudss  --quiet
            """); exit(0)
        else
            error("unknown flag: $a")
        end
    end
    return o
end

###############################################################################
#  Pretty-printer (two-section: timing then accuracy)
###############################################################################

function print_summary(label, rows, ref_phases, z_all, prob, C_stack, D_stack, d_stack)
    println()
    println("=== summary :: $label ===")

    # --- Timing table -------------------------------------------------------
    hdr = @sprintf("%-26s  %10s  %10s  %14s  %13s  %13s",
                   "backend","plan(ms)","fact(ms)",
                   "solve_mean(ms)","solve_min(ms)","pipeline(ms)")
    println(hdr)
    println(repeat("-", length(hdr)))

    fmt_f(v) = v === nothing ? @sprintf("%10s",   "—") : @sprintf("%10.3f",  v)
    fmt_g(v) = v === nothing ? @sprintf("%13s",   "—") : @sprintf("%13.3f",  v)
    fmt_h(v) = v === nothing ? @sprintf("%14s",   "—") : @sprintf("%14.3f",  v)

    for (name, p) in ref_phases
        plan     = haskey(p, :plan)              ? p[:plan]              * 1e3 : 0.0
        fact     = haskey(p, :factorize)         ? p[:factorize]         * 1e3 : 0.0
        mean_ms  = p[:repeated_solve_mean]       * 1e3
        min_ms   = haskey(p, :repeated_solve_min) ? p[:repeated_solve_min] * 1e3 : mean_ms
        pipe_ms  = haskey(p, :total_solve_pipeline) ? p[:total_solve_pipeline] * 1e3 : mean_ms
        @printf("%-26s  %10.3f  %10.3f  %14.3f  %13.3f  %13.3f\n",
                name, plan, fact, mean_ms, min_ms, pipe_ms)
    end
    for r in rows
        name    = string(r.device_kind, "/", r.mode)
        mean_ms = r.total_solve_pipeline * 1e3
        @printf("%-26s  %10s  %10s  %14.3f  %13s  %13.3f\n",
                name, "—", "—", mean_ms, "—", mean_ms)
    end

    # --- Accuracy table -----------------------------------------------------
    ref_z    = get(z_all, "clarabel", nothing)
    ref_z  === nothing && (ref_z = isempty(z_all) ? nothing : first(values(z_all)))
    ref_name = haskey(z_all, "clarabel") ? "clarabel" :
               (isempty(z_all) ? "—" : first(keys(z_all)))

    println()
    @printf("%-26s  %20s  %12s\n", "backend",
            "||z-$(ref_name)||_inf", "constr_viol")
    println(repeat("-", 64))

    all_names = vcat(collect(keys(ref_phases)),
                     [string(r.device_kind, "/", r.mode) for r in rows])
    for name in all_names
        z    = get(z_all, name, nothing)
        err  = (z !== nothing && ref_z !== nothing) ?
               maximum(abs.(z .- ref_z)) : NaN
        viol = z !== nothing ?
               constraint_viol_jl(z, prob, C_stack, D_stack, d_stack) : NaN
        @printf("%-26s  %20.3e  %12.3e\n", name, err, viol)
    end
end

###############################################################################
#  main
###############################################################################

function main(argv = ARGS)
    opts = parse_args(argv)

    prob = create_random_linear_system(
        nx = opts.nx, nu = opts.nu, N = opts.N,
        density = opts.density, seed = opts.seed)

    args = prepare_constrained_lqr_jl(prob; nc = opts.nc, seed = opts.seed)

    kkt = build_constrained_kkt_jl(
        args.Q, args.q, args.R, args.r,
        args.A, args.B, args.c, Vector{Float64}(prob.x0),
        args.hx, args.hu, args.h_bar)

    label = @sprintf("nx=%d nu=%d N=%d nc=%d -> nz=%d nlam=%d KKT=%d×%d",
                     opts.nx, opts.nu, opts.N, opts.nc,
                     kkt.nz, kkt.nlam, kkt.nz + kkt.nlam, kkt.nz + kkt.nlam)
    println("=== problem :: $label ===")

    rows       = NamedTuple[]
    z_all      = Dict{String, Vector{Float64}}()
    ref_phases = Dict{String, Dict{Symbol,Any}}()

    # --- Clarabel reference -------------------------------------------------
    if !opts.no_clarabel
        try
            z, phases = solve_constrained_qp_clarabel_jl(
                kkt; n_iter = opts.n_iter, verbose = !opts.quiet)
            ref_phases["clarabel"] = Dict(
                :repeated_solve_mean => phases.repeated_solve_mean,
                :repeated_solve_min  => phases.repeated_solve_min,
                :total_solve_pipeline=> phases.total_solve_pipeline)
            z_all["clarabel"] = z
        catch e
            println("[skip] clarabel: ", e)
        end
    end

    # --- CuDSS modes --------------------------------------------------------
    if !opts.no_cudss && HAS_CUDA
        for mode in ("general", "symmetric", "spd_schur")
            try
                z, phases = solve_constrained_qp_cudss_jl(
                    kkt; mode = mode, n_iter = opts.n_iter, verbose = !opts.quiet)
                ref_phases["cudss/$mode"] = Dict(
                    :plan                => phases.plan,
                    :factorize           => phases.factorize,
                    :repeated_solve_mean => phases.repeated_solve_mean,
                    :repeated_solve_min  => phases.repeated_solve_min,
                    :total_solve_pipeline=> phases.total_solve_pipeline)
                z_all["cudss/$mode"] = z
            catch e
                println("[skip] cudss/$mode: ", e)
            end
        end
    elseif !opts.no_cudss
        println("[info] no CUDA -- skipping CuDSS rows")
    end

    # --- CPU Riccati rows ---------------------------------------------------
    if !opts.no_cpu
        !opts.quiet && println("--- dev=cpu  mode=sequential ---")
        try
            xs, us, phases = lqt_sequential_constrained_solve_jl(
                args; n_iter = opts.n_iter, verbose = !opts.quiet)
            push!(rows, phases)
            z_all["cpu/sequential"] = pack_z(prob, xs, us)
        catch e
            println("[skip] cpu/sequential: ", e)
        end

        !opts.quiet && println("--- dev=cpu  mode=parallel ---")
        try
            xs, us, phases = lqt_parallel_constrained_solve_jl(
                args; n_iter = opts.n_iter, verbose = !opts.quiet,
                backend = :cpu)
            push!(rows, phases)
            z_all["cpu/parallel"] = pack_z(prob, xs, us)
        catch e
            println("[skip] cpu/parallel: ", e)
        end
    end

    # --- GPU Riccati row ----------------------------------------------------
    if !opts.no_gpu && HAS_CUDA
        !opts.quiet && println("--- dev=gpu  mode=parallel ---")
        try
            xs, us, phases = lqt_parallel_constrained_solve_jl(
                args; n_iter = opts.n_iter, verbose = !opts.quiet,
                backend = :cuda, sync = CUDA.synchronize)
            push!(rows, phases)
            z_all["gpu/parallel"] = pack_z(prob, xs, us)
        catch e
            println("[skip] gpu/parallel: ", e)
        end
    elseif !opts.no_gpu
        println("[info] no CUDA -- skipping GPU rows")
    end

    print_summary(label, rows, ref_phases, z_all, prob, args.hx, args.hu, args.h_bar)
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main(ARGS))
end
