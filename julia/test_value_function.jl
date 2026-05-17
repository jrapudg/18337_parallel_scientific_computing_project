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

## Solve using conditional value-function riccati (serial version first)
eq_cond_terms = conditional_serial_recursion(eq_prob)
@assert norm([norm(K - r.K[1:nu, :], Inf) for (K, r) in zip(K_gt, eq_cond_terms)], Inf) < 1e-10
@assert norm([norm(P - r.P, Inf) for (P, r) in zip(P_gt, eq_cond_terms)], Inf) < 1e-10

# Solve eq problem, compare to eq prob
X, U = forwards_pass(eq_prob, eq_cond_terms, prob.x0)
@assert norm([norm(x - x_sol, Inf) for (x, x_sol) in zip(X, X_eq_sol)], Inf) < 1e-10
@assert norm([norm(u[1:nu] - u_sol, Inf) for (u, u_sol) in zip(U, U_eq_sol)], Inf) < 1e-10
plot(hcat([x for x in X]...)', subplot=1, layout=(2,1))
plot!(hcat([u for u in U]...)', subplot=2)

## Now parallel version TODO: broken when N > 3, need to figure out why
# In the parallel version, we start with N pairs like (i, i + 1) and end with 
# N pairs of (1, i + 1). Each loop k we combine neighbors 2^{k-1} apart.
v_funcs = copy(one_step_v_funcs)
println([(v.start_idx, v.end_idx) for v in v_funcs])
for k in 1:Int(ceil(log(2, eq_prob.N+1)))
    new_v_funcs = copy(v_funcs)
    for i in 1:length(v_funcs) - 2^(k - 1)
        new_v_funcs[i] = combine_value_functions(v_funcs[i], v_funcs[i + 2^(k - 1)])
    end
    v_funcs = new_v_funcs
    println([(v.start_idx, v.end_idx) for v in v_funcs])
end
@assert norm([norm(P - v.Q, Inf) for (P, v) in zip(P_gt, v_funcs)], Inf) < 1e-10