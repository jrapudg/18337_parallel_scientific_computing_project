###############################################################################
#  julia/pas/kkt_constrained_solve.jl
#
#  Julia counterpart of `python/riccati_constrained_jax.py`.
#
#  Constrained TV-LQR with equality constraints  C x + D u + d = 0  at
#  each time step.  Builds on the unconstrained infrastructure in
#  `kkt_riccati_solve.jl` and the constrained scan in `riccati_pas.jl`.
#
#  API
#  ---
#    make_dummy_constraints_jl(N, nx, nu, nc, seed)
#        Build feasible dummy constraints (C = 0, D = random orth, d = 0).
#
#    prepare_constrained_lqr_jl(prob; nc, seed, T)
#        Extend `prepare_lqr_riccati_jl` with constraint arrays.
#
#    build_constrained_kkt_jl(Q, q, R, r, A, B, b, x0, C, D, d)
#        Equality-only KKT including the auxiliary constraints.
#        Returns a NamedTuple (H, g, A_eq, b_eq, K, rhs, nz, nlam, nx, nu, nc, N).
#
#    lqt_sequential_constrained_solve_jl(args; n_iter, verbose)
#    lqt_parallel_constrained_solve_jl(args; n_iter, verbose, backend)
#        Timed wrappers that call the constrained backward pass from RiccatiPAS.
#        Internally, `tvlqt_constrained_*` returns Π in the positive-K convention.
#        The wrappers negate immediately (Pi = -Π, pi = -π) so that the stored
#        gains and rollout match Python's negative-K convention (u = Pi·x + pi).
#
#    solve_constrained_qp_clarabel_jl(kkt; n_iter, verbose)
#        Clarabel reference solve on the constrained equality QP.
#
#    solve_constrained_qp_cudss_jl(kkt; mode, n_iter, verbose)
#        CuDSS solve on the constrained KKT (three modes).
#
#    simulate_and_pack_constrained_jl(Πs, πs, x0, A, B, c, prob)
#        Simulate gains forward and pack trajectory into z vector.
#
#  This file is `include`-d after `kkt_riccati_solve.jl`.
###############################################################################

using LinearAlgebra
using SparseArrays
using Random
using Clarabel
using Printf
using CUDA
using CUDSS

###############################################################################
#  (1)  Dummy constraint generator
###############################################################################

"""
    make_dummy_constraints_jl(N, nx, nu, nc, seed) -> (C, D, d)

Build feasible dummy equality constraints  C x + D u + d = 0  for testing.
The constraint is  D u = 0  (C = 0, d = 0) with D having full row rank,
which is always feasible because u = 0 lies in the null-space of D.

Returns
-------
C :: Array{Float64,3}  (N, nc, nx)   (zeros)
D :: Array{Float64,3}  (N, nc, nu)   (nc rows of a random orthogonal basis)
d :: Matrix{Float64}   (N, nc)        (zeros)
"""
function make_dummy_constraints_jl(N::Int, nx::Int, nu::Int,
                                   nc::Int = 1, seed::Int = 0)
    @assert nc <= nu "nc ($nc) must not exceed nu ($nu)"
    rng = MersenneTwister(seed)
    C = zeros(Float64, N, nc, nx)
    D = zeros(Float64, N, nc, nu)
    d = zeros(Float64, N, nc)
    for k in 1:N
        M = randn(rng, nu, nu)
        F = Matrix(qr(M).Q)           # nu×nu orthogonal
        D[k, :, :] .= F[1:nc, :]     # nc×nu, full row rank
    end
    return C, D, d
end

###############################################################################
#  (2)  Problem preparation
###############################################################################

"""
    prepare_constrained_lqr_jl(prob; nc, seed, T) -> NamedTuple

Extend `prepare_lqr_riccati_jl` with constraint arrays.

Additional fields:
    hx :: Array{T,3}  (N, nc, nx)   constraint on states  (= C)
    hu :: Array{T,3}  (N, nc, nu)   constraint on inputs  (= D)
    h_bar :: Matrix{T}(N, nc)        affine term           (= d)
    x0_c :: Vector{T} (nx)           initial state (for KKT building)
    C :: hx alias
    D :: hu alias
    d_con :: h_bar alias
"""
function prepare_constrained_lqr_jl(prob; nc::Int = 1, seed::Int = 0,
                                    T::Type = Float64)
    base = prepare_lqr_riccati_jl(prob; T = T)
    N    = Int(prob.N)
    nx   = size(prob.A, 1)
    nu   = size(prob.B, 2)
    C, D, d = make_dummy_constraints_jl(N, nx, nu, nc, seed)
    return (x0 = base.x0,
            Q = base.Q, q = base.q,
            R = base.R, r = base.r,
            M = base.M,
            A = base.A, B = base.B, c = base.c,
            hx = T.(C), hu = T.(D), h_bar = T.(d))
end

###############################################################################
#  (3)  Constrained KKT builder
###############################################################################

"""
    build_constrained_kkt_jl(Q, q, R, r, A, B, b, x0, C, D, d) -> NamedTuple

Build the equality-only KKT including dynamics and auxiliary constraints.

Variable layout: z = [x_0, u_0, x_1, u_1, …, x_{N-1}, u_{N-1}, x_N]

Equality rows:
  1. IC:          x_0 = x0                               (nx rows)
  2. Dynamics:    x_{k+1} - A_k x_k - B_k u_k = b_k     (N·nx rows)
  3. Constraints: C_k x_k + D_k u_k + d_k = 0           (N·nc rows)

Returns NamedTuple with:
  H, g, A_eq, b_eq : QP data
  K, rhs            : saddle-point system
  nz, nlam, nx, nu, nc, N
"""
function build_constrained_kkt_jl(Q_stack,     # (N+1, nx, nx)
                                   q_stack,     # (N+1, nx)
                                   R_stack,     # (N,   nu, nu)
                                   r_stack,     # (N,   nu)
                                   A_stack,     # (N,   nx, nx)
                                   B_stack,     # (N,   nx, nu)
                                   b_stack,     # (N,   nx)
                                   x0::AbstractVector,
                                   C_stack,     # (N,  nc, nx)
                                   D_stack,     # (N,  nc, nu)
                                   d_stack)     # (N,  nc)
    N  = size(A_stack, 1)
    nx = size(A_stack, 2)
    nu = size(B_stack, 3)
    nc = size(C_stack, 2)

    nz   = (nx + nu) * N + nx
    nlam = nx + N * nx + N * nc      # IC + dynamics + constraints

    # 1-based index ranges
    x_idx = [(nx + nu) * (k - 1) .+ (1:nx)      for k in 1:(N + 1)]
    u_idx = [(nx + nu) * (k - 1) + nx .+ (1:nu) for k in 1:N]

    # ---------- Hessian H (block-diagonal) ------------------------------------
    H = spzeros(Float64, nz, nz)
    for k in 1:N
        H[x_idx[k], x_idx[k]] = Matrix{Float64}(Q_stack[k, :, :])
        H[u_idx[k], u_idx[k]] = Matrix{Float64}(R_stack[k, :, :])
    end
    H[x_idx[N + 1], x_idx[N + 1]] = Matrix{Float64}(Q_stack[N + 1, :, :])

    g = zeros(Float64, nz)
    for k in 1:N
        g[x_idx[k]] .+= q_stack[k, :]
        g[u_idx[k]] .+= r_stack[k, :]
    end
    g[x_idx[N + 1]] .+= q_stack[N + 1, :]

    # ---------- Equality constraint matrix A_eq --------------------------------
    A_eq = spzeros(Float64, nlam, nz)

    # IC: x_0 = x0
    A_eq[1:nx, x_idx[1]] = I(nx)

    # Dynamics: x_{k+1} - A_k x_k - B_k u_k = b_k
    for k in 1:N
        r0 = nx + (k - 1) * nx
        A_eq[r0 + 1 : r0 + nx, x_idx[k]]     = -Matrix{Float64}(A_stack[k, :, :])
        A_eq[r0 + 1 : r0 + nx, u_idx[k]]     = -Matrix{Float64}(B_stack[k, :, :])
        A_eq[r0 + 1 : r0 + nx, x_idx[k + 1]] =  I(nx)
    end

    # Constraints: C_k x_k + D_k u_k = -d_k
    for k in 1:N
        r0 = nx + N * nx + (k - 1) * nc
        A_eq[r0 + 1 : r0 + nc, x_idx[k]] = Matrix{Float64}(C_stack[k, :, :])
        A_eq[r0 + 1 : r0 + nc, u_idx[k]] = Matrix{Float64}(D_stack[k, :, :])
    end

    # RHS
    b_eq = zeros(Float64, nlam)
    b_eq[1:nx] .= x0
    for k in 1:N
        r0 = nx + (k - 1) * nx
        b_eq[r0 + 1 : r0 + nx] .= b_stack[k, :]
    end
    for k in 1:N
        r0 = nx + N * nx + (k - 1) * nc
        b_eq[r0 + 1 : r0 + nc] .= -d_stack[k, :]
    end

    # ---------- Saddle-point KKT block ----------------------------------------
    K_top = sparse([H A_eq'])
    K_bot = sparse([A_eq spzeros(Float64, nlam, nlam)])
    K = sparse([K_top; K_bot])
    dropzeros!(K)

    rhs = [-g; b_eq]

    return (H = H, g = g, A_eq = A_eq, b_eq = b_eq, K = K, rhs = rhs,
            nz = nz, nlam = nlam, nx = nx, nu = nu, nc = nc, N = N)
end

###############################################################################
#  (4)  Sequential constrained backward-pass timer
###############################################################################

"""
    lqt_sequential_constrained_solve_jl(args; n_iter, verbose) -> (xs, us, phases)

Time `tvlqt_constrained_sequential` (one warm-up + n_iter timed backward passes).

`tvlqt_constrained_sequential` returns Π in the *positive-K* convention
(Π = G⁻¹H + …).  We negate immediately to match Python's *negative-K*
convention (Pi = -G⁻¹H - …, u = Pi·x + pi), so `rollout_jl` is called
without any sign flip.
"""
function lqt_sequential_constrained_solve_jl(args::NamedTuple;
                                              n_iter::Int = 10,
                                              verbose::Bool = true)
    # Warm-up — negate gains to match Python's negative-K convention
    Π_raw, π_raw, _, _, _, _ = tvlqt_constrained_sequential(
        args.Q, args.q, args.R, args.r, args.M,
        args.A, args.B, args.c,
        args.hx, args.hu, args.h_bar)
    Pi, pi = -Π_raw, -π_raw
    xs, us = rollout_jl(Pi, pi, args.x0, args.A, args.B, args.c)

    bw_sum = 0.0
    @inbounds for _ in 1:n_iter
        t0 = time_ns()
        Π_raw, π_raw, _, _, _, _ = tvlqt_constrained_sequential(
            args.Q, args.q, args.R, args.r, args.M,
            args.A, args.B, args.c,
            args.hx, args.hu, args.h_bar)
        bw_sum += (time_ns() - t0) * 1e-9
    end

    Pi, pi = -Π_raw, -π_raw
    xs, us = rollout_jl(Pi, pi, args.x0, args.A, args.B, args.c)

    bw_mean = bw_sum / max(n_iter, 1)
    phases = (backend = "constrained seq jl",
              backward_mean = bw_mean, forward_mean = 0.0,
              total_solve_pipeline = bw_mean,
              n_iter = n_iter,
              device_kind = "cpu", mode = "sequential")
    if verbose
        @printf("[constrained seq jl]  bw %.3f ms\n", 1000 * bw_mean)
    end
    return xs, us, phases
end

###############################################################################
#  (5)  Parallel constrained backward-pass timer
###############################################################################

"""
    lqt_parallel_constrained_solve_jl(args; n_iter, verbose, backend, sync)
        -> (xs, us, phases)

Time `tvlqt_constrained_pas_accumulate`.  backend ∈ (:cpu, :cuda).
Gains are negated on return to match Python's negative-K convention.
"""
function lqt_parallel_constrained_solve_jl(args::NamedTuple;
                                           n_iter::Int = 10,
                                           verbose::Bool = true,
                                           backend::Symbol = :cpu,
                                           sync = () -> nothing)
    # Warm-up
    Π_raw, π_raw, _, _, _, _ = tvlqt_constrained_pas_accumulate(
        args.Q, args.q, args.R, args.r, args.M,
        args.A, args.B, args.c,
        args.hx, args.hu, args.h_bar;
        backend = backend)
    sync()
    Pi, pi = -Π_raw, -π_raw
    xs, us = rollout_jl(Pi, pi, args.x0, args.A, args.B, args.c)

    bw_sum = 0.0
    @inbounds for _ in 1:n_iter
        t0 = time_ns()
        Π_raw, π_raw, _, _, _, _ = tvlqt_constrained_pas_accumulate(
            args.Q, args.q, args.R, args.r, args.M,
            args.A, args.B, args.c,
            args.hx, args.hu, args.h_bar;
            backend = backend)
        sync()
        bw_sum += (time_ns() - t0) * 1e-9
    end

    Pi, pi = -Π_raw, -π_raw
    xs, us = rollout_jl(Pi, pi, args.x0, args.A, args.B, args.c)

    bw_mean = bw_sum / max(n_iter, 1)
    device_kind = backend === :cuda ? "gpu" : "cpu"
    phases = (backend = "constrained par jl ($backend)",
              backward_mean = bw_mean, forward_mean = 0.0,
              total_solve_pipeline = bw_mean,
              n_iter = n_iter,
              device_kind = device_kind, mode = "parallel")
    if verbose
        @printf("[constrained par jl/%s]  bw %.3f ms\n",
                String(backend), 1000 * bw_mean)
    end
    return xs, us, phases
end

###############################################################################
#  (6)  Clarabel reference for the constrained QP
###############################################################################

"""
    solve_constrained_qp_clarabel_jl(kkt; n_iter, verbose) -> (z, phases)

Clarabel reference solve for the equality-constrained QP built by
`build_constrained_kkt_jl`.
"""
function solve_constrained_qp_clarabel_jl(kkt::NamedTuple;
                                          n_iter::Int = 20,
                                          verbose::Bool = true)
    H    = kkt.H
    g    = kkt.g
    A_eq = kkt.A_eq
    b_eq = kkt.b_eq
    nlam = kkt.nlam

    cones    = [Clarabel.ZeroConeT(nlam)]
    settings = Clarabel.Settings(verbose = false)

    # Warm-up
    solver  = Clarabel.Solver(H, g, A_eq, b_eq, cones, settings)
    results = Clarabel.solve!(solver)
    z = Vector{Float64}(results.x)

    total_sum = 0.0
    @inbounds for _ in 1:n_iter
        solver = Clarabel.Solver(H, g, A_eq, b_eq, cones, settings)
        t0 = time_ns()
        results = Clarabel.solve!(solver)
        total_sum += (time_ns() - t0) * 1e-9
        z = Vector{Float64}(results.x)
    end

    mean_t = total_sum / max(n_iter, 1)
    phases = (backend = "clarabel constrained jl",
              repeated_solve_mean = mean_t,
              repeated_solve_min  = mean_t,
              total_solve_pipeline = mean_t,
              n_iter = n_iter)
    if verbose
        @printf("[clarabel constrained jl]  solve(mean %d)=%.3f ms\n",
                n_iter, 1000 * mean_t)
    end
    return z, phases
end

###############################################################################
#  (7)  CuDSS solver for the constrained QP
###############################################################################

"""
    solve_constrained_qp_cudss_jl(kkt; mode, n_iter, verbose) -> (z, phases)

Solve the constrained QP KKT system with CuDSS.  Delegates to the
already-defined `solve_kkt_cudss_jl`.  For `"spd_schur"` it builds the
Schur complement `S = A_eq H^{-1} A_eq^T` (exploiting block-diagonal H)
and recovers the primal variable from the dual.
"""
function solve_constrained_qp_cudss_jl(kkt::NamedTuple;
                                       mode::AbstractString = "symmetric",
                                       n_iter::Int = 20,
                                       verbose::Bool = true)
    nx, nu, nc, N = kkt.nx, kkt.nu, kkt.nc, kkt.N

    if mode in ("general", "symmetric")
        sol, _, phases = solve_kkt_cudss_jl(kkt.K, kkt.rhs;
                                            mode = mode,
                                            n_iter = n_iter,
                                            verbose = verbose)
        z = sol[1:kkt.nz]

    elseif mode == "spd_schur"
        # Build block-diagonal H^{-1} exploiting the (nx+nu) block structure
        stride = nx + nu
        Hinv = spzeros(Float64, kkt.nz, kkt.nz)
        for k in 1:N
            xr = (k - 1) * stride .+ (1:nx)
            ur = (k - 1) * stride + nx .+ (1:nu)
            Hinv[xr, xr] = inv(Matrix(kkt.H[xr, xr]))
            Hinv[ur, ur] = inv(Matrix(kkt.H[ur, ur]))
        end
        xrT = N * stride .+ (1:nx)
        Hinv[xrT, xrT] = inv(Matrix(kkt.H[xrT, xrT]))

        S  = sparse(kkt.A_eq * Hinv * kkt.A_eq')
        S  = sparse(0.5 .* (S + S'))
        dropzeros!(S)
        rS = -(kkt.A_eq * (Hinv * kkt.g)) - kkt.b_eq

        lam, _, phases = solve_kkt_cudss_jl(S, rS;
                                             mode = "spd_schur",
                                             n_iter = n_iter,
                                             verbose = verbose)
        z = Vector{Float64}(-Hinv * (kkt.g + kkt.A_eq' * lam))

    else
        throw(ArgumentError("mode must be \"general\", \"symmetric\", or \"spd_schur\""))
    end
    return z, phases
end

###############################################################################
#  (8)  Simulate gains forward and pack trajectory
###############################################################################

"""
    simulate_and_pack_constrained_jl(Pi, pi, x0, A, B, c, prob) -> z

Simulate  u_t = Pi·x_t + pi  from x0 using time-varying dynamics A, B, c
and pack into a flat z vector matching the KKT primal layout.

`Pi` and `pi` must be in Python's *negative-K* convention (u = Pi·x + pi
where Pi is the output of the timing wrappers in this file, or equivalently
`-Π` where Π is the raw output of `tvlqt_constrained_*`).
"""
function simulate_and_pack_constrained_jl(Pi::AbstractArray,
                                          pi::AbstractMatrix,
                                          x0::AbstractVector,
                                          A::AbstractArray,
                                          B::AbstractArray,
                                          c::AbstractMatrix,
                                          prob)
    xs, us = rollout_jl(Pi, pi, x0, A, B, c)
    return pack_z(prob, xs, us)
end

###############################################################################
#  (9)  Constraint violation helper
###############################################################################

"""
    constraint_viol_jl(z, prob, C_stack, D_stack, d_stack) -> Float64

Max constraint violation  max_k ||C_k x_k + D_k u_k + d_k||_inf  over t=0..N-1.
"""
function constraint_viol_jl(z::AbstractVector,
                             prob,
                             C_stack::AbstractArray,
                             D_stack::AbstractArray,
                             d_stack::AbstractMatrix)
    nx = size(prob.A, 1)
    nu = size(prob.B, 2)
    N  = Int(prob.N)
    stride = nx + nu
    viol = 0.0
    for k in 1:N
        xk = z[(k - 1) * stride + 1 : (k - 1) * stride + nx]
        uk = z[(k - 1) * stride + nx + 1 : k * stride]
        r  = C_stack[k, :, :] * xk + D_stack[k, :, :] * uk + d_stack[k, :]
        v  = maximum(abs.(r))
        viol = max(viol, v)
    end
    return viol
end
