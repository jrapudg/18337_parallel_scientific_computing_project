using Pkg; Pkg.activate(joinpath(@__DIR__, ".."))
using LinearAlgebra
using Plots
using Revise
using ForwardDiff
using Printf
include(joinpath(@__DIR__, "random_linear_system.jl"))
include(joinpath(@__DIR__, "utils.jl"))
include(joinpath(@__DIR__, "qp_forms.jl"))
include(joinpath(@__DIR__, "recursions.jl"))
include(joinpath(@__DIR__, "log_domain.jl"))
include(joinpath(@__DIR__, "value_functions.jl"))

# Generate a problem
nx, nu, N = 2, 1, 10
prob = create_random_linear_system(nx=nx, nu=nu, N=N, seed =34);

# Convert to Markovian general form (todo just construct)
# min 0.5x'*Qx + 0.5*u'Ru + x'Fu + x'*q + u'*r
# s.t A*x + B*u + Ap*xp + b = 0
#     C*x + D*u + c = 0
#     E*x + G*u + g >= 0
gen_prob = let 
    Q, R, F, Qf, q, r, qf = prob.Q, prob.R, zeros(nx, nu), prob.Qn, zeros(nx), zeros(nu), zeros(nx)
    A, B, Ap, b = prob.A, prob.B, -I(nx), zeros(nx)
    C, D, c = zeros(0, nx), zeros(0, nu), zeros(0)
    E, G, g = zeros(2*nu, nx), [I(nu); -I(nu)], [-prob.umin; prob.umax]
    MarkovianQP(Q, R, F, Qf, q, r, qf, A, B, Ap, b, C, D, c, E, G, g, prob.N)
end

# Convert to QP general form (also solves with Clarabel as baseline)
qp, X_sol, U_sol = QP(gen_prob, x0=prob.x0)
plot(hcat([x for x in X_sol]...)', subplot=1, layout=(2,1))
plot!(hcat([u for u in U_sol]...)', subplot=2)

### Test riccati without inequalities

# Construct riccati QP without inequalities
eq_prob = let 
    Q, R, F, Qf, q, r, qf = prob.Q, prob.R, zeros(nx, nu), prob.Qn, zeros(nx), zeros(nu), zeros(nx)
    A, B, Ap, b = prob.A, prob.B, -I(nx), zeros(nx)
    C, D, c = zeros(0, nx), zeros(0, nu), zeros(0)
    E, G, g = zeros(0, nx), zeros(0, nu), zeros(0)
    RiccatiQP(Q, R, F, Qf, q, r, qf, A, B, Ap, b, C, D, c, prob.N)
end

# Solve QP
z = [qp.H qp.A_eq'; qp.A_eq 0*I] \ [-qp.g; -qp.b_eq]
X_eq_sol, U_eq_sol = [z[xi] for xi in gen_prob.x_idx], [z[ui] for ui in gen_prob.u_idx]
plot(hcat([x for x in X_eq_sol]...)', subplot=1, layout=(2,1))
plot!(hcat([u for u in U_eq_sol]...)', subplot=2)

# Get serial recursion, compare to fhlqr
eq_terms = serial_recursion(eq_prob)
K_gt, P_gt = fhlqr(prob.A, prob.B, prob.Q, prob.R, prob.Qn, prob.N)
@assert norm([norm(K - r.K[1:nu, :], Inf) for (K, r) in zip(K_gt, eq_terms)], Inf) < 1e-10
@assert norm([norm(P - r.P, Inf) for (P, r) in zip(P_gt, eq_terms)], Inf) < 1e-10

# Solve eq problem, compare to eq prob
X, U = forwards_pass(eq_prob, eq_terms, prob.x0)
@assert norm([norm(x - x_sol, Inf) for (x, x_sol) in zip(X, X_eq_sol)], Inf) < 1e-10
@assert norm([norm(u[1:nu] - u_sol, Inf) for (u, u_sol) in zip(U, U_eq_sol)], Inf) < 1e-10
plot(hcat([x for x in X]...)', subplot=1, layout=(2,1))
plot!(hcat([u for u in U]...)', subplot=2)

### Solve problem with log-domain interior point method

# Solve with log-domain
X, U, ld_steps = log_domain_qp_solve(qp, gen_prob.x_idx, gen_prob.u_idx)
plot(hcat([x for x in X]...)', subplot=1, layout=(2,1))
plot!(hcat([x for x in X_sol]...)', subplot=1, layout=(2,1))
plot!(hcat([u for u in U_sol]...)', subplot=2)
@assert norm([norm(x - x_sol, Inf) for (x, x_sol) in zip(X, X_sol)], Inf) < 1e-4
@assert norm([norm(u - u_sol, Inf) for (u, u_sol) in zip(U, U_sol)], Inf) < 1e-4

# Take a step of the log-domain method, compute linearized QP, solve and compare to Clarabel step
step = ld_steps[2]
# for step in ld_steps
    X, U = [step.z[xi] for xi in gen_prob.x_idx], [step.z[ui] for ui in gen_prob.u_idx]
    σ_idx, λ_idx, ic_idx = [size(qp.H, 1) + size(qp.A_eq, 1) .+ σi for σi in gen_prob.ineq_idx], [size(qp.H, 1) + gen_prob.nx .+ di for di in gen_prob.dyn_idx], size(qp.H, 1) .+ (1:gen_prob.nx)
    λ = [step.z[λi] for λi in λ_idx]
    σ = [step.z[σi] for σi in σ_idx]
    ineq_prob = linearize_Markovian_log_domain_QP(gen_prob, X, U, step.z[ic_idx], λ, σ, step.κ)
    ineq_terms = serial_recursion_eq(ineq_prob)
    ineq_cond_terms = conditional_serial_recursion(ineq_prob)
    dX, dU = forwards_pass(ineq_prob, ineq_terms, prob.x0 - X[1])
    # Assemble dz
    dz = zeros(length(step.z))
    [dz[xi] = dX for (xi, dX) in zip(gen_prob.x_idx, dX)]
    [dz[ui] = dU[1:nu] for (ui, dU) in zip(gen_prob.u_idx, dU)]
    [dz[σi] = du[nu .+ (1:gen_prob.nineq)] for (σi, du) in zip(σ_idx, dU)]
    [dz[λi] = du[nu + 2*gen_prob.nineq .+ (1:nx)] for (λi, du) in zip(λ_idx, dU)]
    dz[ic_idx] = -(gen_prob.Q*(X[1] + dX[1]) + gen_prob.A'*(λ[1] + dz[λ_idx[1]]) + step.z[ic_idx])
    @assert norm(step.dz - dz, Inf) < 1e-12
# end

# Solve with log-domain using serial riccati for linear system
X, U, ld_steps = riccati_log_domain_qp_solve(gen_prob, qp, prob.x0);
plot(hcat([x for x in X]...)', subplot=1, layout=(2,1))
plot!(hcat([x for x in X_sol]...)', subplot=1, layout=(2,1))
plot!(hcat([u for u in U_sol]...)', subplot=2)
@assert norm([norm(x - x_sol, Inf) for (x, x_sol) in zip(X, X_sol)], Inf) < 1e-4
@assert norm([norm(u - u_sol, Inf) for (u, u_sol) in zip(U, U_sol)], Inf) < 1e-4