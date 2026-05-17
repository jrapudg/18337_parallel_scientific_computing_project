###############################################################################
#  julia/pas/bench_scanbang_vs_previous.jl
#
#  Compare Riccati PAS implementations:
#
#    1. CPU PAS reference (`tvlqt_pas_accumulate(...; backend=:cpu)`)
#    2. allocation-per-call custom CUDA kernel (`tvlqt_pas_kernel`)
#    3. preallocated custom Hillis-Steele kernel (`tvlqt_inplace_kernel!`)
#    4. preallocated mutating scan backend (`tvlqt_scanbang!`)
#    5. cuBLAS strided-batched GEMM (`tvlqt_cublas!`)
#    6. cooperative SoA single-launch kernel (`tvlqt_coop_soa!`)
#
#  Run from the repo root:
#
#      julia --project julia/pas/bench_scanbang_vs_previous.jl
#
#  Optional args:
#      --nx 8 --nu 4 --N 100 --iters 50 --seed 13
#
#  Note: the Riccati element uses StaticArrays. Very large Nx values can
#  make CUDA compilation expensive or fail because the operator expands to
#  large fully-unrolled matrix algebra.
###############################################################################

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))

using LinearAlgebra
using Printf
using Random
using StaticArrays

include("riccati_pas.jl")
using .RiccatiPAS
include("riccati_pas_inplace.jl")
include("riccati_pas_scanbang.jl")
include("riccati_pas_multithread.jl")
include("riccati_pas_cooperative.jl")
include("riccati_pas_cublas.jl")
include("riccati_pas_coop_soa.jl")

const HAS_CUDA = try
    @eval using CUDA
    CUDA.functional()
catch
    false
end

function parse_args(args)
    opts = Dict{String, String}()
    i = 1
    while i <= length(args)
        key = args[i]
        if startswith(key, "--")
            i == length(args) && error("missing value for $key")
            opts[key[3:end]] = args[i + 1]
            i += 2
        else
            error("unknown argument: $key")
        end
    end
    return (
        Nx = parse(Int, get(opts, "nx", "8")),
        Nu = parse(Int, get(opts, "nu", "4")),
        N = parse(Int, get(opts, "N", "100")),
        iters = parse(Int, get(opts, "iters", "50")),
        seed = parse(Int, get(opts, "seed", "13")),
    )
end

function random_lqt(; Nx::Int, Nu::Int, Thorizon::Int,
                    T::Type = Float64, seed::Int = 0)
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
        Q[k, :, :] .= S' * S + T(0.1) * I
        q[k, :]    .= T.(randn(rng, Nx))
    end
    for k in 1:Thorizon
        Su = T.(randn(rng, Nu, Nu))
        R[k, :, :] .= Su' * Su + T(0.5) * I
        r[k, :]    .= T.(randn(rng, Nu))
        M[k, :, :] .= T(0.01) .* T.(randn(rng, Nx, Nu))
        A[k, :, :] .= T(0.9)  .* T.(randn(rng, Nx, Nx)) ./ sqrt(T(Nx))
        B[k, :, :] .= T.(randn(rng, Nx, Nu)) ./ sqrt(T(Nx))
        c[k, :]    .= T(0.01) .* T.(randn(rng, Nx))
    end
    return (Q = Q, q = q, R = R, r = r, M = M, A = A, B = B, c = c)
end

function time_reused(f, label, iters)
    GC.gc()
    if HAS_CUDA
        CUDA.reclaim()
        CUDA.synchronize()
    end
    t0 = time_ns()
    for _ in 1:iters
        f()
    end
    HAS_CUDA && CUDA.synchronize()
    dt_ms = (time_ns() - t0) / 1e6
    @printf("%-34s %10.3f ms total   %10.3f ms/solve\n",
            label, dt_ms, dt_ms / iters)
end

function maxerr(A, B)
    return maximum(abs.(A .- B))
end

function main()
    opts = parse_args(ARGS)
    Nx, Nu, Thorizon = opts.Nx, opts.Nu, opts.N

    HAS_CUDA || error("CUDA is not functional; scan_bang benchmark requires CUDA.")

    println("=== Riccati PAS scan! comparison ===")
    println("Nx=$Nx Nu=$Nu N=$Thorizon iters=$(opts.iters) seed=$(opts.seed)")

    lqt = random_lqt(; Nx = Nx, Nu = Nu, Thorizon = Thorizon, seed = opts.seed)

    println("\nBuilding CPU reference...")
    _, _, P_cpu, p_cpu = tvlqt_pas_accumulate(
        lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c;
        Nx = Nx, Nu = Nu, backend = :cpu,
    )

    ws_kernel   = build_workspace(RiccatiElem{Nx, Nu, Float64}, Thorizon)
    ws_scan     = build_workspace(RiccatiElem{Nx, Nu, Float64}, Thorizon)
    ws_blelloch = build_workspace(RiccatiElem{Nx, Nu, Float64}, Thorizon)
    ws_mt       = build_workspace(RiccatiElem{Nx, Nu, Float64}, Thorizon)
    ws_coop     = build_workspace(RiccatiElem{Nx, Nu, Float64}, Thorizon)
    ws_cublas   = build_cublas_workspace(Nx, Nu, Float64, Thorizon)
    ws_csoa     = build_cublas_workspace(Nx, Nu, Float64, Thorizon)

    println("\nWarmup...")
    P_kernel, p_kernel = tvlqt_inplace_kernel!(
        ws_kernel, lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)
    CUDA.synchronize()

    P_blelloch, p_blelloch = tvlqt_inplace_cuda!(
        ws_blelloch, lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)
    CUDA.synchronize()

    P_mt, p_mt = tvlqt_mt_kernel!(
        ws_mt, lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)
    CUDA.synchronize()

    P_coop, p_coop = tvlqt_cooperative!(
        ws_coop, lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)
    CUDA.synchronize()

    P_cublas, p_cublas = tvlqt_cublas!(
        ws_cublas, lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)
    CUDA.synchronize()

    shmem_csoa  = (10 * Nx * Nx + 2 * Nx) * sizeof(Float64)
    shmem_limit = CUDA.attribute(device(), CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)
    csoa_ok     = shmem_csoa <= shmem_limit

    P_csoa = nothing
    p_csoa = nothing
    if csoa_ok
        try
            P_csoa, p_csoa = tvlqt_coop_soa!(
                ws_csoa, lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)
            CUDA.synchronize()
        catch e
            csoa_ok = false
            if isa(e, CUDA.CuError)
                @printf("[skip] coop_soa: cooperative launch failed (%s) — n=%d blocks × %d threads likely exceeds GPU resident-block limit\n",
                        e, Thorizon + 1, Nx)
            else
                rethrow(e)
            end
        end
    else
        @printf("[skip] coop_soa: requires %d KB SMEM/block, GPU limit is %d KB\n",
                shmem_csoa ÷ 1024, shmem_limit ÷ 1024)
    end

    # CUDA.accumulate! uses a shared-memory scan that needs
    # 2 * nextpow(2, N+1) * sizeof(elem) bytes per block.  For large RiccatiElem
    # this exceeds the GPU limit (48 KB), causing a DomainError in prevpow(2,0).
    # Detect this up front and skip the scanbang rows gracefully.
    elem_bytes = sizeof(RiccatiElem{Nx, Nu, Float64, Nx*Nx})
    shmem_needed = 2 * nextpow(2, Thorizon + 1) * elem_bytes
    shmem_limit  = CUDA.attribute(device(), CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)
    scanbang_ok  = shmem_needed <= shmem_limit

    P_scan = nothing
    p_scan = nothing
    if scanbang_ok
        P_scan, p_scan = tvlqt_scanbang!(
            ws_scan, lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)
        CUDA.synchronize()
    else
        @printf("[skip] mutating scan_bang!: CUDA.accumulate! requires %d KB shared memory, GPU limit is %d KB\n",
                shmem_needed ÷ 1024, shmem_limit ÷ 1024)
    end

    println("\nCorrectness vs CPU PAS")
    kernel_P_err    = maxerr(P_kernel, P_cpu)
    kernel_p_err    = maxerr(p_kernel, p_cpu)
    blelloch_P_err  = maxerr(P_blelloch, P_cpu)
    blelloch_p_err  = maxerr(p_blelloch, p_cpu)
    mt_P_err        = maxerr(P_mt, P_cpu)
    mt_p_err        = maxerr(p_mt, p_cpu)
    coop_P_err      = maxerr(P_coop, P_cpu)
    coop_p_err      = maxerr(p_coop, p_cpu)
    cublas_P_err    = maxerr(P_cublas, P_cpu)
    cublas_p_err    = maxerr(p_cublas, p_cpu)
    @printf("%-38s P maxerr %.3e   p maxerr %.3e\n",
            "preallocated custom kernel", kernel_P_err, kernel_p_err)
    @printf("%-38s P maxerr %.3e   p maxerr %.3e\n",
            "Blelloch global-mem scan", blelloch_P_err, blelloch_p_err)
    @printf("%-38s P maxerr %.3e   p maxerr %.3e\n",
            "multi-thread kernel (Nx threads)", mt_P_err, mt_p_err)
    @printf("%-38s P maxerr %.3e   p maxerr %.3e\n",
            "single-launch cooperative", coop_P_err, coop_p_err)
    @printf("%-38s P maxerr %.3e   p maxerr %.3e\n",
            "cuBLAS strided-batched GEMM", cublas_P_err, cublas_p_err)
    if csoa_ok
        csoa_P_err = maxerr(P_csoa, P_cpu)
        csoa_p_err = maxerr(p_csoa, p_cpu)
        @printf("%-38s P maxerr %.3e   p maxerr %.3e\n",
                "cooperative SoA single-launch", csoa_P_err, csoa_p_err)
    end
    if scanbang_ok
        scan_P_err = maxerr(P_scan, P_cpu)
        scan_p_err = maxerr(p_scan, p_cpu)
        @printf("%-34s P maxerr %.3e   p maxerr %.3e\n",
                "mutating scan_bang!", scan_P_err, scan_p_err)
        if scan_P_err > 1e-6 || scan_p_err > 1e-6
            @warn "mutating scan_bang! does not match CPU PAS; benchmark is throughput-only for this CUDA/GPUArrays version"
        end
    end

    println("\nThroughput with persistent buffers")
    time_reused("preallocated custom kernel", opts.iters) do
        tvlqt_inplace_kernel!(
            ws_kernel, lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)
    end
    time_reused("Blelloch global-mem scan", opts.iters) do
        tvlqt_inplace_cuda!(
            ws_blelloch, lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)
    end
    time_reused("multi-thread kernel (Nx threads)", opts.iters) do
        tvlqt_mt_kernel!(
            ws_mt, lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)
    end
    time_reused("single-launch cooperative", opts.iters) do
        tvlqt_cooperative!(
            ws_coop, lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)
    end
    time_reused("cuBLAS strided-batched GEMM", opts.iters) do
        tvlqt_cublas!(
            ws_cublas, lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)
    end
    if csoa_ok
        time_reused("cooperative SoA single-launch", opts.iters) do
            tvlqt_coop_soa!(
                ws_csoa, lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)
        end
    end
    if scanbang_ok
        time_reused("mutating scan_bang!", opts.iters) do
            tvlqt_scanbang!(
                ws_scan, lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c)
        end
    end

    println("\nAllocation-per-call comparison")
    time_reused("alloc-per-call custom kernel", max(1, min(opts.iters, 10))) do
        tvlqt_pas_kernel(
            lqt.Q, lqt.q, lqt.R, lqt.r, lqt.M, lqt.A, lqt.B, lqt.c;
            Nx = Nx, Nu = Nu)
    end
end

main()
