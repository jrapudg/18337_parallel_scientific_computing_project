###############################################################################
#  julia/pas/kkt_riccati_solve.jl
#
#  Julia counterpart of `python/kkt_riccati_solve.py`.
#
#  Glue between the Riccati primitives in `riccati_pas.jl` and the random MPC
#  problem generator in `julia/random_linear_system.jl`:
#
#    * `prepare_lqr_riccati_jl(prob)`  -- NamedTuple from
#      `create_random_linear_system` -> stacked (Q, q, R, r, M, A, B, c) arrays
#      consumed by `tvlqt_sequential` / `tvlqt_pas_accumulate`.
#    * `rollout_jl(K, k, x0, A, B, c)` -- forward rollout of the closed-loop
#      dynamics `u_t = K[t] x_t + k[t]`, `x_{t+1} = A[t] x_t + B[t] u_t + c[t]`.
#    * `lqt_sequential_riccati_solve_jl` / `lqt_parallel_riccati_solve_jl` --
#      timed wrappers (warm-up + n_iter timed reps), mirror the API of
#      `lqt_sequential_riccati_solve_jax` / `lqt_parallel_riccati_solve_jax`.
#    * `solve_qp_clarabel_equality_only` -- Clarabel reference solve on the
#      equality-only QP (drops the box bounds in `solve_qp` so the primal
#      layout matches the Riccati `pack_z` output).
#    * `pack_z(prob, xs, us)` -- pack `[(x_k, u_k) for k=0..N-1] + [x_N]` into
#      a flat primal vector matching `python/kkt_riccati_solve.py::_pack_z`
#      and `python/kkt_cudss_solve.py`.
#
#  This file is `include`-d (not a module): it relies on `RiccatiPAS` having
#  been brought into scope by the caller via `include("riccati_pas.jl"); using
#  .RiccatiPAS`.
###############################################################################

using LinearAlgebra
using SparseArrays
using Clarabel
using Printf
using CUDA
using CUDA.CUSPARSE
using CUDSS

###############################################################################
#  Sparse KKT artefacts shared by Clarabel/CuDSS wrappers
###############################################################################

struct EqualityKKTJL
    H::SparseMatrixCSC{Float64, Int}
    g::Vector{Float64}
    A_eq::SparseMatrixCSC{Float64, Int}
    b_eq::Vector{Float64}
    K::SparseMatrixCSC{Float64, Int}
    rhs::Vector{Float64}
    nz::Int
    nlam::Int
    nx::Int
    nu::Int
    N::Int
end

function build_equality_kkt_jl(prob)
    A_dyn_blk = Matrix{Float64}(prob.A)
    B_dyn_blk = Matrix{Float64}(prob.B)
    Q  = Matrix{Float64}(prob.Q)
    R  = Matrix{Float64}(prob.R)
    Qn = Matrix{Float64}(prob.Qn)
    x0 = Vector{Float64}(prob.x0)

    N  = Int(prob.N)
    nx = size(A_dyn_blk, 2)
    nu = size(B_dyn_blk, 2)

    nz = nx * (N + 1) + nu * N
    x_idx = [(nx + nu) * (k - 1) .+ (1:nx)      for k in 1:(N + 1)]
    u_idx = [(nx + nu) * (k - 1) + nx .+ (1:nu) for k in 1:N]

    H = spzeros(Float64, nz, nz)
    @inbounds for k in 1:N
        H[x_idx[k], x_idx[k]] = Q
        H[u_idx[k], u_idx[k]] = R
    end
    H[x_idx[end], x_idx[end]] = Qn
    g = zeros(Float64, nz)

    nlam = nx * (N + 1)
    A_ic = spzeros(Float64, nx, nz)
    A_ic[:, x_idx[1]] = I(nx)

    A_dyn = spzeros(Float64, nx * N, nz)
    dyn_idx = [nx * (k - 1) .+ (1:nx) for k in 1:N]
    @inbounds for k in 1:N
        # Python convention: x_{k+1} - A*x_k - B*u_k = 0.
        A_dyn[dyn_idx[k], x_idx[k]]     = -A_dyn_blk
        A_dyn[dyn_idx[k], u_idx[k]]     = -B_dyn_blk
        A_dyn[dyn_idx[k], x_idx[k + 1]] =  I(nx)
    end

    A_eq = sparse([A_ic; A_dyn])
    b_eq = [x0; zeros(Float64, nx * N)]

    K_top = sparse([H A_eq'])
    K_bot = sparse([A_eq spzeros(Float64, nlam, nlam)])
    K = sparse([K_top; K_bot])
    dropzeros!(K)

    rhs = [-g; b_eq]
    return EqualityKKTJL(H, g, A_eq, b_eq, K, rhs, nz, nlam, nx, nu, N)
end

function build_schur_complement_jl(kkt::EqualityKKTJL)
    nx, nu, N = kkt.nx, kkt.nu, kkt.N
    Hinv = spzeros(Float64, kkt.nz, kkt.nz)
    @inbounds for k in 1:N
        base = (k - 1) * (nx + nu)
        xr = base .+ (1:nx)
        ur = base + nx .+ (1:nu)
        Hinv[xr, xr] = inv(Matrix(kkt.H[xr, xr]))
        Hinv[ur, ur] = inv(Matrix(kkt.H[ur, ur]))
    end
    xrN = N * (nx + nu) .+ (1:nx)
    Hinv[xrN, xrN] = inv(Matrix(kkt.H[xrN, xrN]))

    S = sparse(kkt.A_eq * Hinv * kkt.A_eq')
    S = sparse(0.5 .* (S + S'))
    dropzeros!(S)
    rS = -(kkt.A_eq * (Hinv * kkt.g)) - kkt.b_eq
    return S, rS, Hinv
end

function _cudss_phases_dict(plan_s::Float64, factor_s::Float64,
                            warmup_s::Float64, times::Vector{Float64},
                            mode::String)
    n = length(times)
    repeated_mean = n == 0 ? 0.0 : sum(times) / n
    repeated_min = n == 0 ? 0.0 : minimum(times)
    repeated_max = n == 0 ? 0.0 : maximum(times)
    return (backend = "cudss jl",
            mode = mode,
            plan = plan_s,
            factorize = factor_s,
            solve_warmup = warmup_s,
            repeated_solve_mean = repeated_mean,
            repeated_solve_min = repeated_min,
            repeated_solve_max = repeated_max,
            n_repeated = n,
            total_solve_pipeline = plan_s + factor_s + repeated_mean)
end

function _print_cudss_report(phases, n_iter::Int)
    @printf("[cudss jl/%10s] plan=%.2f ms | factor=%.2f ms | warmup=%.3f ms | solve(mean over %d)=%.3f ms [min=%.3f, max=%.3f]\n",
            phases.mode,
            1000 * phases.plan,
            1000 * phases.factorize,
            1000 * phases.solve_warmup,
            n_iter,
            1000 * phases.repeated_solve_mean,
            1000 * phases.repeated_solve_min,
            1000 * phases.repeated_solve_max)
end

###############################################################################
#  (1) Problem -> Riccati array stacks
###############################################################################

"""
    prepare_lqr_riccati_jl(prob; T = Float64) -> NamedTuple

Convert a `prob` returned by `create_random_linear_system` into the stacked
TV-LQR arrays that `tvlqt_sequential` / `tvlqt_pas_accumulate` consume.

The MPC problem is

    min   ∑_{k=0}^{N-1} (½ x_kᵀ Q x_k + ½ u_kᵀ R u_k) + ½ x_Nᵀ Q_n x_N
    s.t.  x_{k+1} = A x_k + B u_k,   x_0 = prob.x0

so it is time-invariant with no linear / cross / drift terms: we tile the
shared `A, B, Q, R` blocks across `N` stages and place `Q_n` at index
`N + 1`.

Returned NamedTuple fields (matching the JAX layout used in
`prepare_lqr_riccati_jax`):

    x0 :: Vector{T},  size (nx,)
    Q  :: Array{T,3}, size (N+1, nx, nx)
    q  :: Matrix{T},  size (N+1, nx)
    R  :: Array{T,3}, size (N,   nu, nu)
    r  :: Matrix{T},  size (N,   nu)
    M  :: Array{T,3}, size (N,   nx, nu)
    A  :: Array{T,3}, size (N,   nx, nx)
    B  :: Array{T,3}, size (N,   nx, nu)
    c  :: Matrix{T},  size (N,   nx)
"""
function prepare_lqr_riccati_jl(prob; T::Type = Float64)
    A_mat = Matrix{T}(prob.A)
    B_mat = Matrix{T}(prob.B)
    Q_mat = Matrix{T}(prob.Q)
    R_mat = Matrix{T}(prob.R)
    Qn_mat = Matrix{T}(prob.Qn)
    x0 = Vector{T}(prob.x0)

    nx = size(A_mat, 1)
    nu = size(B_mat, 2)
    N  = Int(prob.N)

    # Cost stacks
    Q_stack = Array{T}(undef, N + 1, nx, nx)
    @inbounds for k in 1:N
        Q_stack[k, :, :] .= Q_mat
    end
    Q_stack[N + 1, :, :] .= Qn_mat
    q_stack = zeros(T, N + 1, nx)

    R_stack = Array{T}(undef, N, nu, nu)
    @inbounds for k in 1:N
        R_stack[k, :, :] .= R_mat
    end
    r_stack = zeros(T, N, nu)
    M_stack = zeros(T, N, nx, nu)

    # Dynamics stacks
    A_stack = Array{T}(undef, N, nx, nx)
    B_stack = Array{T}(undef, N, nx, nu)
    @inbounds for k in 1:N
        A_stack[k, :, :] .= A_mat
        B_stack[k, :, :] .= B_mat
    end
    c_stack = zeros(T, N, nx)

    return (x0 = x0,
            Q = Q_stack, q = q_stack,
            R = R_stack, r = r_stack,
            M = M_stack,
            A = A_stack, B = B_stack, c = c_stack)
end

###############################################################################
#  (2) Forward rollout
###############################################################################

"""
    rollout_jl(K, k, x0, A, B, c) -> (xs, us)

Forward simulate the closed-loop system

    u_t = K[t] x_t + k[t]
    x_{t+1} = A[t] x_t + B[t] u_t + c[t]

starting from `x0`.  Mirrors `python/riccati_jax.py::rollout`.

Inputs:
    K  :: Array{T,3}, (N, nu, nx)
    k  :: Matrix{T},  (N, nu)
    x0 :: Vector{T},  (nx,)
    A  :: Array{T,3}, (N, nx, nx)
    B  :: Array{T,3}, (N, nx, nu)
    c  :: Matrix{T},  (N, nx)

Returns:
    xs :: Matrix{T}, (N+1, nx) -- states including terminal
    us :: Matrix{T}, (N,   nu)
"""
function rollout_jl(K::AbstractArray{T,3}, k::AbstractMatrix{T},
                    x0::AbstractVector{T},
                    A::AbstractArray{T,3}, B::AbstractArray{T,3},
                    c::AbstractMatrix{T}) where {T}
    Tn = size(A, 1)
    nx = size(A, 2)
    nu = size(B, 3)
    xs = Array{T}(undef, Tn + 1, nx)
    us = Array{T}(undef, Tn, nu)
    xs[1, :] .= x0

    @inbounds for t in 1:Tn
        Kt = view(K, t, :, :)        # (nu, nx)
        kt = view(k, t, :)           # (nu,)
        Ak = view(A, t, :, :)        # (nx, nx)
        Bk = view(B, t, :, :)        # (nx, nu)
        ck = view(c, t, :)           # (nx,)
        xt = view(xs, t, :)          # (nx,)

        ut = Kt * xt .+ kt
        us[t, :] .= ut
        xs[t + 1, :] .= Ak * xt .+ Bk * ut .+ ck
    end
    return xs, us
end

###############################################################################
#  (3) Sequential timing wrapper
###############################################################################

"""
    lqt_sequential_riccati_solve_jl(args; n_iter=10, verbose=true)
        -> (xs, us, phases)

Time the sequential O(N) Riccati backward + forward pass on the inputs
`args` produced by `prepare_lqr_riccati_jl`.

Performs one untimed warm-up call (to amortise first-touch JIT and any
SMatrix specialisations), then `n_iter` timed iterations of
`tvlqt_sequential` (backward) and `rollout_jl` (forward).
"""
function lqt_sequential_riccati_solve_jl(args::NamedTuple;
                                         n_iter::Int = 10,
                                         verbose::Bool = true)
    # Warm-up
    K, kff, _, _ = tvlqt_sequential(args.Q, args.q, args.R, args.r, args.M,
                                    args.A, args.B, args.c)
    xs, us = rollout_jl(K, kff, args.x0, args.A, args.B, args.c)

    bw_sum = 0.0
    fw_sum = 0.0
    @inbounds for _ in 1:n_iter
        t0 = time_ns()
        K, kff, _, _ = tvlqt_sequential(args.Q, args.q, args.R, args.r, args.M,
                                        args.A, args.B, args.c)
        bw_sum += (time_ns() - t0) * 1e-9

        t0 = time_ns()
        xs, us = rollout_jl(K, kff, args.x0, args.A, args.B, args.c)
        fw_sum += (time_ns() - t0) * 1e-9
    end

    n = max(n_iter, 1)
    bw_mean = bw_sum / n
    fw_mean = fw_sum / n
    total   = bw_mean + fw_mean
    phases = (backend = "riccati seq jl",
              backward_sum = bw_sum, forward_sum = fw_sum,
              backward_mean = bw_mean, forward_mean = fw_mean,
              total_solve_pipeline = total,
              n_iter = n_iter,
              device_kind = "cpu", mode = "sequential")
    if verbose
        @printf("[riccati sequential jl]  bw %.3f ms  fw %.3f ms  total %.3f ms\n",
                1000 * bw_mean, 1000 * fw_mean, 1000 * total)
    end
    return xs, us, phases
end

###############################################################################
#  (4) Parallel (associative-scan) timing wrapper
###############################################################################

"""
    lqt_parallel_riccati_solve_jl(args; n_iter=10, verbose=true,
                                  backend = :cpu, sync = () -> nothing)
        -> (xs, us, phases)

Time the O(log N) parallel associative-scan Riccati pass.  `backend` is
forwarded to `tvlqt_pas_accumulate` and is one of:

    :cpu   -- `Base.accumulate`, on host arrays
    :cuda  -- `CUDA.accumulate` on `CuVector{RiccatiElem}`

`sync` is invoked after each device call; pass `CUDA.synchronize` when
benchmarking the GPU backend so the reported wall-clock includes kernel +
transfer time.  The default no-op is correct for `backend = :cpu`.
"""
function lqt_parallel_riccati_solve_jl(args::NamedTuple;
                                       n_iter::Int = 10,
                                       verbose::Bool = true,
                                       backend::Symbol = :cpu,
                                       sync = () -> nothing)
    # Warm-up
    K, kff, _, _ = tvlqt_pas_accumulate(args.Q, args.q, args.R, args.r, args.M,
                                        args.A, args.B, args.c;
                                        backend = backend)
    sync()
    xs, us = rollout_jl(K, kff, args.x0, args.A, args.B, args.c)

    bw_sum = 0.0
    fw_sum = 0.0
    @inbounds for _ in 1:n_iter
        t0 = time_ns()
        K, kff, _, _ = tvlqt_pas_accumulate(args.Q, args.q, args.R, args.r, args.M,
                                            args.A, args.B, args.c;
                                            backend = backend)
        sync()
        bw_sum += (time_ns() - t0) * 1e-9

        t0 = time_ns()
        xs, us = rollout_jl(K, kff, args.x0, args.A, args.B, args.c)
        fw_sum += (time_ns() - t0) * 1e-9
    end

    n = max(n_iter, 1)
    bw_mean = bw_sum / n
    fw_mean = fw_sum / n
    total   = bw_mean + fw_mean
    device_kind = backend === :cuda ? "gpu" : "cpu"
    phases = (backend = "riccati par jl ($backend)",
              backward_sum = bw_sum, forward_sum = fw_sum,
              backward_mean = bw_mean, forward_mean = fw_mean,
              total_solve_pipeline = total,
              n_iter = n_iter,
              device_kind = device_kind, mode = "parallel")
    if verbose
        @printf("[riccati parallel jl/%s]  bw %.3f ms  fw %.3f ms  total %.3f ms\n",
                String(backend), 1000 * bw_mean, 1000 * fw_mean, 1000 * total)
    end
    return xs, us, phases
end

###############################################################################
#  (5) Preallocated GPU parallel timing wrapper
###############################################################################

"""
    lqt_parallel_riccati_solve_jl_inplace(args; n_iter=10, verbose=true,
                                          sync = () -> nothing)
        -> (xs, us, phases)

Time the GPU parallel associative-scan Riccati pass using the preallocated
custom CUDA kernel from `riccati_pas_inplace.jl`.

The workspace is allocated once before warm-up and reused across all timed
iterations.  This is the Julia row to compare against the Python
`gpu/parallel` row in `python/bench_riccati_cpu_gpu.py` when the goal is
steady-state MPC throughput rather than allocation-per-call timing.
"""
function lqt_parallel_riccati_solve_jl_inplace(args::NamedTuple;
                                               n_iter::Int = 10,
                                               verbose::Bool = true,
                                               sync = () -> nothing)
    Nx = size(args.Q, 2)
    Nu = size(args.R, 2)
    T = eltype(args.Q)
    Thorizon = size(args.A, 1)

    ws = build_workspace(RiccatiElem{Nx, Nu, T}, Thorizon)

    # Warm-up: compile kernels and populate buffers before timed reps.
    Ps, ps = tvlqt_inplace_kernel!(ws, args.Q, args.q, args.R, args.r, args.M,
                                   args.A, args.B, args.c)
    sync()
    K, kff = extract_gains(Ps, ps, args.Q, args.q, args.R, args.r, args.M,
                           args.A, args.B, args.c, Val(Nx), Val(Nu), T)
    xs, us = rollout_jl(K, kff, args.x0, args.A, args.B, args.c)

    bw_sum = 0.0
    fw_sum = 0.0
    @inbounds for _ in 1:n_iter
        t0 = time_ns()
        Ps, ps = tvlqt_inplace_kernel!(ws, args.Q, args.q, args.R, args.r,
                                       args.M, args.A, args.B, args.c)
        sync()
        K, kff = extract_gains(Ps, ps, args.Q, args.q, args.R, args.r, args.M,
                               args.A, args.B, args.c, Val(Nx), Val(Nu), T)
        bw_sum += (time_ns() - t0) * 1e-9

        t0 = time_ns()
        xs, us = rollout_jl(K, kff, args.x0, args.A, args.B, args.c)
        fw_sum += (time_ns() - t0) * 1e-9
    end

    n = max(n_iter, 1)
    bw_mean = bw_sum / n
    fw_mean = fw_sum / n
    total = bw_mean + fw_mean
    phases = (backend = "riccati par jl cuda inplace",
              backward_sum = bw_sum, forward_sum = fw_sum,
              backward_mean = bw_mean, forward_mean = fw_mean,
              total_solve_pipeline = total,
              n_iter = n_iter,
              device_kind = "gpu", mode = "parallel-inplace")
    if verbose
        @printf("[riccati parallel jl/cuda inplace]  bw %.3f ms  fw %.3f ms  total %.3f ms\n",
                1000 * bw_mean, 1000 * fw_mean, 1000 * total)
    end
    return xs, us, phases
end

###############################################################################
#  (6) Equality-only Clarabel reference solve
###############################################################################

"""
    solve_qp_clarabel_equality_only(prob; n_iter=10, verbose=true)
        -> (z, phases)

Clarabel reference for the equality-only QP

    min  ½ zᵀ H z
    s.t. A_eq z = b_eq

where the primal layout is `[(x_k, u_k) for k=0..N-1] + [x_N]`, matching
`pack_z` and `python/kkt_cudss_solve.py::solve_qp_clarabel_equality_only`.

The equality block is just the IC + dynamics constraints from
`julia/random_linear_system.jl::solve_qp` -- the box bounds are dropped so
the Clarabel solution agrees with the (unconstrained) Riccati one.
"""
function solve_qp_clarabel_equality_only(prob; n_iter::Int = 10,
                                         verbose::Bool = true)
    A_dyn_blk = Matrix{Float64}(prob.A)
    B_dyn_blk = Matrix{Float64}(prob.B)
    Q  = Matrix{Float64}(prob.Q)
    R  = Matrix{Float64}(prob.R)
    Qn = Matrix{Float64}(prob.Qn)

    x0 = Vector{Float64}(prob.x0)
    N  = Int(prob.N)
    nx = size(A_dyn_blk, 2)
    nu = size(B_dyn_blk, 2)

    # Primal indexing: [(x_k, u_k) for k=0..N-1] + [x_N]
    nz = nx * (N + 1) + nu * N
    x_idx = [(nx + nu) * (k - 1) .+ (1:nx)             for k in 1:(N + 1)]
    u_idx = [(nx + nu) * (k - 1) + nx .+ (1:nu)        for k in 1:N]

    # Cost
    H = spzeros(nz, nz)
    g = zeros(nz)
    @inbounds for k in 1:N
        H[x_idx[k], x_idx[k]] = Q
        H[u_idx[k], u_idx[k]] = R
    end
    H[x_idx[end], x_idx[end]] = Qn

    # IC: x_0 = x0
    A_ic = spzeros(nx, nz)
    A_ic[:, x_idx[1]] = I(nx)

    # Dynamics: x_{k+1} = A x_k + B u_k  <=>  A x_k + B u_k - x_{k+1} = 0
    dyn_idx = [nx * (k - 1) .+ (1:nx) for k in 1:N]
    A_dyn = spzeros(nx * N, nz)
    @inbounds for k in 1:N
        A_dyn[dyn_idx[k], x_idx[k]]     =  A_dyn_blk
        A_dyn[dyn_idx[k], u_idx[k]]     =  B_dyn_blk
        A_dyn[dyn_idx[k], x_idx[k + 1]] = -I(nx)
    end

    # Equality-only stack
    A_eq = sparse([A_ic; A_dyn])
    b_eq = [x0; zeros(nx * N)]
    cones = [Clarabel.ZeroConeT(nx), Clarabel.ZeroConeT(nx * N)]

    # Suppress per-solve banner from Clarabel; we report the wall-clock mean.
    settings = Clarabel.Settings(verbose = false)

    # Warm-up (construct + solve once, untimed).
    solver = Clarabel.Solver(H, g, A_eq, b_eq, cones, settings)
    results = Clarabel.solve!(solver)
    z = Vector{Float64}(results.x)

    # Each iteration constructs a fresh Solver (Clarabel.solve! mutates state)
    # but only the solve! call itself is timed -- matching the Python bench in
    # `python/kkt_cudss_solve.py::solve_qp_clarabel_equality_only`.
    total_sum = 0.0
    @inbounds for _ in 1:n_iter
        solver = Clarabel.Solver(H, g, A_eq, b_eq, cones, settings)
        t0 = time_ns()
        results = Clarabel.solve!(solver)
        total_sum += (time_ns() - t0) * 1e-9
        z = Vector{Float64}(results.x)
    end

    n = max(n_iter, 1)
    mean_t = total_sum / n
    phases = (backend = "clarabel eq-only jl",
              repeated_solve_sum = total_sum,
              repeated_solve_mean = mean_t,
              total_solve_pipeline = mean_t,
              n_iter = n_iter)
    if verbose
        @printf("[clarabel eq-only jl]    total %.3f ms (mean over %d iters)\n",
                1000 * mean_t, n_iter)
    end
    return z, phases
end

###############################################################################
#  (7) Equality-only CuDSS solve
###############################################################################

"""
    solve_kkt_cudss_jl(K, rhs; mode="symmetric", n_iter=20, verbose=true)
        -> (z, times, phases)

Solve the sparse linear system `K * z = rhs` on an NVIDIA GPU with CUDSS.jl.
This mirrors `python/kkt_cudss_solve.py::solve_kkt_cudss`.

`mode` controls the matrix structure passed to cuDSS:

    "general"   -- full sparse matrix, LU-style factorization
    "symmetric" -- lower triangle only, LDLᵀ-style factorization
    "spd_schur" -- lower triangle only, Cholesky-style factorization

The function performs analysis, factorization, one warmup solve, then
`n_iter` timed solve phases reusing the same factorization.
"""
function solve_kkt_cudss_jl(K::SparseMatrixCSC, rhs::AbstractVector;
                            mode::AbstractString = "symmetric",
                            n_iter::Int = 20,
                            verbose::Bool = true)
    if !(mode in ("general", "symmetric", "spd_schur"))
        throw(ArgumentError("mode must be \"general\", \"symmetric\", or \"spd_schur\"; got $(repr(mode))"))
    end

    K_local = if mode == "general"
        sparse(Float64.(K))
    elseif mode == "symmetric"
        sparse(tril(Float64.(K)))
    else
        sparse(triu(Float64.(K)))
    end
    dropzeros!(K_local)

    n = size(K_local, 1)
    if size(K_local, 2) != n
        throw(DimensionMismatch("K must be square, got $(size(K_local))"))
    end
    if length(rhs) != n
        throw(DimensionMismatch("rhs length $(length(rhs)) does not match K size $n"))
    end

    structure = mode == "general" ? "G" : mode == "symmetric" ? "S" : "SPD"
    triangle = mode == "general" ? 'F' : mode == "symmetric" ? 'L' : 'U'

    A_gpu = CUDA.CUSPARSE.CuSparseMatrixCSR(K_local)
    b_gpu = CUDA.CuVector(Vector{Float64}(rhs))
    x_gpu = CUDA.CuVector(zeros(Float64, n))

    solver = CUDSS.CudssSolver(A_gpu, structure, triangle)

    t0 = time_ns()
    CUDSS.cudss("analysis", solver, x_gpu, b_gpu; asynchronous = false)
    CUDA.synchronize()
    t_analysis = (time_ns() - t0) * 1e-9

    t0 = time_ns()
    CUDSS.cudss("factorization", solver, x_gpu, b_gpu; asynchronous = false)
    CUDA.synchronize()
    t_factor = (time_ns() - t0) * 1e-9

    t0 = time_ns()
    CUDSS.cudss("solve", solver, x_gpu, b_gpu; asynchronous = false)
    CUDA.synchronize()
    t_warmup = (time_ns() - t0) * 1e-9

    times = Vector{Float64}(undef, n_iter)
    @inbounds for k in 1:n_iter
        t0 = time_ns()
        CUDSS.cudss("solve", solver, x_gpu, b_gpu; asynchronous = false)
        CUDA.synchronize()
        times[k] = (time_ns() - t0) * 1e-9
    end

    z = Vector{Float64}(Array(x_gpu))
    phases = _cudss_phases_dict(t_analysis, t_factor, t_warmup, times, String(mode))
    if verbose
        _print_cudss_report(phases, n_iter)
    end
    return z, times, phases
end

"""
    solve_qp_cudss_jl(prob; mode="symmetric", n_iter=20, verbose=true)
        -> (z, phases)

Build the equality-only MPC KKT system for `prob` and solve it with CUDSS.jl.
For `"general"` and `"symmetric"` this solves the full saddle-point KKT and
returns the primal slice.  For `"spd_schur"` it forms
`S = A_eq * H^-1 * A_eq'`, solves for the dual variable, then recovers the
primal variable with `z = -H^-1 * (g + A_eq' * lambda)`.
"""
function solve_qp_cudss_jl(prob; mode::AbstractString = "symmetric",
                           n_iter::Int = 20,
                           verbose::Bool = true)
    kkt = build_equality_kkt_jl(prob)
    if mode in ("general", "symmetric")
        sol, _, phases = solve_kkt_cudss_jl(kkt.K, kkt.rhs;
                                            mode = mode,
                                            n_iter = n_iter,
                                            verbose = verbose)
        z = sol[1:kkt.nz]
    elseif mode == "spd_schur"
        S, rS, Hinv = build_schur_complement_jl(kkt)
        lambda, _, phases = solve_kkt_cudss_jl(S, rS;
                                               mode = "spd_schur",
                                               n_iter = n_iter,
                                               verbose = verbose)
        z = -Hinv * (kkt.g + kkt.A_eq' * lambda)
        z = Vector{Float64}(z)
    else
        throw(ArgumentError("mode must be \"general\", \"symmetric\", or \"spd_schur\"; got $(repr(mode))"))
    end
    return z, phases
end

# Backward-compatible wrappers matching the Python names.
solve_kkt_cudss(args...; kwargs...) = solve_kkt_cudss_jl(args...; kwargs...)
solve_qp_cudss(args...; kwargs...) = solve_qp_cudss_jl(args...; kwargs...)

###############################################################################
#  (8) Pack Riccati (xs, us) into the Clarabel/CuDSS primal layout
###############################################################################

"""
    pack_z(prob, xs, us) -> Vector{Float64}

Pack `[(x_k, u_k) for k=0..N-1] + [x_N]` into a flat `z` vector.  `xs` is
`(N+1, nx)`; `us` is `(N, nu)`.  Mirrors
`python/bench_riccati_cpu_gpu.py::_pack_z`.
"""
function pack_z(prob, xs::AbstractMatrix, us::AbstractMatrix)
    nx = size(prob.A, 1)
    nu = size(prob.B, 2)
    N  = Int(prob.N)
    stride = nx + nu
    z = Vector{Float64}(undef, nx * (N + 1) + nu * N)
    @inbounds for k in 1:N
        base = (k - 1) * stride
        z[base + 1 : base + nx]            .= xs[k, :]
        z[base + nx + 1 : base + nx + nu]  .= us[k, :]
    end
    z[N * stride + 1 : N * stride + nx] .= xs[N + 1, :]
    return z
end
