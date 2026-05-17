###############################################################################
#  julia/pas/bench_riccati_vs_clarabel.jl
#
#  Julia counterpart of `python/bench_riccati_cpu_gpu.py`.
#
#  Wall-clock benchmark of the Julia Riccati solvers on the equality-only MPC
#  QP built by `julia/random_linear_system.jl::create_random_linear_system`,
#  with a Clarabel reference solve for cross-checking.
#
#  Backends measured:
#
#      cpu / sequential                -- backward scan via StaticArrays.
#      cpu / parallel    (accumulate)  -- Base.accumulate over RiccatiElem.
#      gpu / parallel-inplace          -- preallocated custom CUDA scan kernel.
#      clarabel          (eq-only)     -- direct sparse QP for cross-check.
#
#  Run from the repo root with:
#      julia --project julia/pas/bench_riccati_vs_clarabel.jl --nx 60 --nu 12 --N 100 --n-iter 50
#
#  CLI (mirrors the Python bench):
#      --nx <int>        state dim   (must be even; default 10)
#      --nu <int>        input dim   (default 3)
#      --N  <int>        MPC horizon (default 20)
#      --density <f>     A,B sparsity (default 1.0; 1.0 = dense)
#      --seed <int>      RNG seed (default 1)
#      --n-iter <int>    timed solve repetitions (default 20)
#      --no-cpu          skip CPU rows
#      --no-gpu          skip GPU rows
#      --no-clarabel     skip Clarabel reference
#      --quiet           silence per-run banners
###############################################################################

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))

using LinearAlgebra
using SparseArrays
using Random
using Printf

# --- Riccati primitives ----------------------------------------------------
include(joinpath(@__DIR__, "riccati_pas.jl"))
using .RiccatiPAS

# --- Preallocated CUDA PAS workspace path ----------------------------------
include(joinpath(@__DIR__, "riccati_pas_inplace.jl"))

# --- Problem generator + Clarabel reference --------------------------------
include(joinpath(@__DIR__, "..", "random_linear_system.jl"))

# --- Adapter / timing wrappers --------------------------------------------
include(joinpath(@__DIR__, "kkt_riccati_solve.jl"))

# --- Optional CUDA detection ----------------------------------------------
const HAS_CUDA = try
    @eval using CUDA
    CUDA.functional()
catch
    false
end

###############################################################################
#  Tiny CLI parser (avoids a hard ArgParse dep)
###############################################################################

mutable struct BenchOpts
    nx::Int
    nu::Int
    N::Int
    density::Float64
    seed::Int
    n_iter::Int
    no_cpu::Bool
    no_gpu::Bool
    no_clarabel::Bool
    quiet::Bool
end

BenchOpts() = BenchOpts(10, 3, 20, 1.0, 1, 20, false, false, false, false)

function _next_value(argv, i, name)
    i + 1 > length(argv) && error("missing value for $name")
    return argv[i + 1]
end

function parse_args(argv::AbstractVector{<:AbstractString})
    o = BenchOpts()
    i = 1
    while i <= length(argv)
        a = argv[i]
        if a == "--nx"
            o.nx = parse(Int, _next_value(argv, i, a)); i += 2
        elseif a == "--nu"
            o.nu = parse(Int, _next_value(argv, i, a)); i += 2
        elseif a == "--N"
            o.N = parse(Int, _next_value(argv, i, a)); i += 2
        elseif a == "--density"
            o.density = parse(Float64, _next_value(argv, i, a)); i += 2
        elseif a == "--seed"
            o.seed = parse(Int, _next_value(argv, i, a)); i += 2
        elseif a == "--n-iter"
            o.n_iter = parse(Int, _next_value(argv, i, a)); i += 2
        elseif a == "--no-cpu"
            o.no_cpu = true; i += 1
        elseif a == "--no-gpu"
            o.no_gpu = true; i += 1
        elseif a == "--no-clarabel"
            o.no_clarabel = true; i += 1
        elseif a == "--quiet"
            o.quiet = true; i += 1
        elseif a == "-h" || a == "--help"
            println("""
            usage: julia --project julia/pas/bench_riccati_vs_clarabel.jl [opts]

              --nx <int>        state dim (must be even; default 10)
              --nu <int>        input dim (default 3)
              --N  <int>        MPC horizon (default 20)
              --density <f>     A,B sparsity in (0,1] (default 1.0 = dense)
              --seed <int>      RNG seed (default 1)
              --n-iter <int>    timed solve repetitions (default 20)
              --no-cpu          skip CPU rows
              --no-gpu          skip GPU rows
              --no-clarabel     skip Clarabel reference
              --quiet           silence per-run banners
            """)
            exit(0)
        else
            error("unknown flag: $a")
        end
    end
    return o
end

###############################################################################
#  Pretty-printer
###############################################################################

function print_summary(label::AbstractString,
                       rows::Vector,
                       z_all::Dict{String, Vector{Float64}},
                       clarabel_phases::Union{Nothing, NamedTuple})
    println()
    println("=== summary :: $label ===")
    header = @sprintf("%-22s  %11s  %11s  %10s",
                      "backend", "bw_mean(ms)", "fw_mean(ms)", "total(ms)")
    println(header)
    println(repeat("-", length(header)))
    if clarabel_phases !== nothing
        @printf("%-22s  %11s  %11s  %10.3f\n",
                "clarabel", "-", "-",
                1000 * clarabel_phases.repeated_solve_mean)
    end
    for r in rows
        name = string(r.device_kind, "/", r.mode)
        @printf("%-22s  %11.3f  %11.3f  %10.3f\n",
                name,
                1000 * r.backward_mean,
                1000 * r.forward_mean,
                1000 * r.total_solve_pipeline)
    end

    if haskey(z_all, "clarabel")
        ref = z_all["clarabel"]
        println()
        @printf("%-22s  %22s\n", "backend", "||z - z_clarabel||_inf")
        for (name, z) in z_all
            name == "clarabel" && continue
            err = maximum(abs.(z .- ref))
            @printf("%-22s  %22.3e\n", name, err)
        end
    end
end

###############################################################################
#  main
###############################################################################

function main(argv::AbstractVector{<:AbstractString} = ARGS)
    opts = parse_args(argv)

    println("=== Julia / Riccati backends ===")
    println("  cpu  : sequential (StaticArrays scan)")
    println("  cpu  : parallel   (Base.accumulate over RiccatiElem)")
    if HAS_CUDA && !opts.no_gpu
        println("  gpu  : parallel-inplace (preallocated custom CUDA scan)")
    elseif !opts.no_gpu
        println("  [info] no functional CUDA -- skipping GPU rows")
    end

    prob = create_random_linear_system(nx = opts.nx, nu = opts.nu, N = opts.N,
                                       density = opts.density, seed = opts.seed)

    label = @sprintf("nx=%d nu=%d N=%d -> nz+nlam=%d",
                     opts.nx, opts.nu, opts.N,
                     (opts.nx + opts.nu) * opts.N + opts.nx +
                     opts.nx * (opts.N + 1))
    println("=== problem :: $label ===")

    args = prepare_lqr_riccati_jl(prob)

    rows = NamedTuple[]
    z_all = Dict{String, Vector{Float64}}()
    clarabel_phases = nothing

    # --- Clarabel reference -------------------------------------------------
    if !opts.no_clarabel
        try
            z_ref, clarabel_phases = solve_qp_clarabel_equality_only(
                prob; n_iter = opts.n_iter, verbose = !opts.quiet)
            z_all["clarabel"] = z_ref
        catch e
            println("[skip] clarabel: ", typeof(e).name.name, ": ", e)
            clarabel_phases = nothing
        end
    end

    # --- CPU rows -----------------------------------------------------------
    if !opts.no_cpu
        if !opts.quiet
            println("--- dev=cpu  mode=sequential ---")
        end
        try
            xs, us, phases = lqt_sequential_riccati_solve_jl(
                args; n_iter = opts.n_iter, verbose = !opts.quiet)
            push!(rows, phases)
            z_all["cpu/sequential"] = pack_z(prob, xs, us)
        catch e
            println("[skip] cpu/sequential: ", e)
        end

        if !opts.quiet
            println("--- dev=cpu  mode=parallel ---")
        end
        try
            xs, us, phases = lqt_parallel_riccati_solve_jl(
                args; n_iter = opts.n_iter, verbose = !opts.quiet,
                backend = :cpu)
            push!(rows, phases)
            z_all["cpu/parallel"] = pack_z(prob, xs, us)
        catch e
            println("[skip] cpu/parallel: ", e)
        end
    end

    # --- GPU row (parallel/preallocated custom kernel) ----------------------
    if !opts.no_gpu && HAS_CUDA
        if !opts.quiet
            println("--- dev=gpu  mode=parallel-inplace ---")
        end
        try
            xs, us, phases = lqt_parallel_riccati_solve_jl_inplace(
                args; n_iter = opts.n_iter, verbose = !opts.quiet,
                sync = CUDA.synchronize)
            push!(rows, phases)
            z_all["gpu/parallel-inplace"] = pack_z(prob, xs, us)
        catch e
            println("[skip] gpu/parallel-inplace: ", e)
        end
    end

    print_summary(label, rows, z_all, clarabel_phases)
    return 0
end

# ---------------------------------------------------------------------------
# Entry point: only run main() when executed as a script (`julia bench.jl ...`),
# not when `include`-d from the REPL or another script.
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    exit(main(ARGS))
end
