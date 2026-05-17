retract(x, κ) = κ*exp.(x/κ)
function log_domain_qp_solve(qp::QP, x_idx, u_idx)
    nz, n_eq, n_ineq = size(qp.H, 1), size(qp.A_eq, 1), size(qp.A_ineq, 1)
    z_idx, λ_vec_idx, σ_idx = 1:nz, nz .+ (1:n_eq), nz + n_eq .+ (1:n_ineq)

    function kkt_residual(z, κ)
        z, λ, σ = z[z_idx], z[λ_vec_idx], z[σ_idx]
        μ = retract(-σ, κ)
        s = retract(σ, κ)
        return [
            qp.H*z + qp.g + qp.A_eq'*λ - qp.A_ineq'*μ
            qp.A_eq*z + qp.b_eq
            qp.A_ineq*z + qp.b_ineq - s
        ]
    end
    # Save everything from the step
    steps = []
    function kkt_step(z, r, κ)
        dr_dz = FD.jacobian(_z -> kkt_residual(_z, κ), z)
        dz = -dr_dz \ r
        push!(steps, (z=copy(z), dz=dz, r=kkt_residual(z, κ), dr_dz=dr_dz, κ = κ))
        return dz, dr_dz, r
    end
    z_guess = zeros(nz + n_eq + n_ineq); 
    
    for i in 1:-1:-3
        κ = 10.0^i

        if i != 1
            z_guess[σ_idx] = z_guess[σ_idx] ./ 10 .- (κ * log(1 / 10))
        end
        residual(z) = kkt_residual(z, κ)
        step(z, r) = kkt_step(z, r, κ)
        kkt_res = residual(z_guess)
        @printf "iter = %d\tr = %1.2e\t%1.2e\n" -i+2 norm(kkt_res, Inf) κ
        z_guess = newton(residual, step, z_guess)
    end
    X_sol, U_sol = [z_guess[xi] for xi in x_idx], [z_guess[ui] for ui in u_idx]
    return X_sol, U_sol, steps
end

function linearize_Markovian_log_domain_QP(qp::MarkovianQP, X, U, λ_ic, λ, σ, κ)
    nx = qp.nx
    nu = qp.nu + qp.nineq
    neq = qp.neq + qp.nineq
    x_idx = [(nx + nu)*(k - 1) .+ (1:nx) for k in 1:qp.N+1]
    u_idx = [(nx + nu)*(k - 1) + nx .+ (1:nu) for k in 1:qp.N]
    eq_idx = [neq*(k - 1) .+ (1:neq) for k in 1:qp.N]

    lin_prob = RiccatiQP([], [], [], qp.Qf, [], [], qp.qf + qp.Qf*X[end] + qp.Ap'*λ[end], 
                        [], [], [], [], 
                        [], [], [], 
                        qp.N, qp.nx, qp.nu + qp.nineq, qp.neq + qp.nineq,
                        x_idx, u_idx, qp.dyn_idx, eq_idx)

    for k = 1:qp.N
        # Compute residuals and jacobians
        r_pos = retract(σ[k], κ)
        r_neg = retract(-σ[k], κ)
        J_pos = FD.jacobian(_σ -> retract(_σ, κ), σ[k])
        J_neg = FD.jacobian(_σ -> retract(_σ, κ), -σ[k])

        # Cost terms
        push!(lin_prob.Q, qp.Q)
        push!(lin_prob.R, blockdiag(sparse(qp.R), sparse(J_pos*J_neg)))
        push!(lin_prob.F, [qp.F zeros(qp.nx, qp.nineq)])
        if k == 1
            push!(lin_prob.q, qp.Q*X[k] + qp.q + qp.A'*λ[k] + λ_ic)
        else
            push!(lin_prob.q, qp.Q*X[k] + qp.q + qp.A'*λ[k] + qp.Ap'*λ[k-1]) # TODO: add  -qp.E'*r_neg to the next affine term
        end
        push!(lin_prob.r, [qp.R*U[k] + qp.r + qp.B'*λ[k]; -J_pos*r_neg])

        # Dynamics terms
        push!(lin_prob.A, qp.A)
        push!(lin_prob.B, [qp.B zeros(qp.nx, qp.nineq)])
        push!(lin_prob.Ap, -I(qp.nx))
        push!(lin_prob.b, qp.A*X[k] + qp.B*U[k] + qp.Ap*X[k + 1])

        # Equality constraint terms
        push!(lin_prob.C, [qp.C; qp.E])
        push!(lin_prob.D, [qp.D zeros(qp.neq, qp.nineq); qp.G -J_pos])
        push!(lin_prob.c, [qp.C*X[k+1] + qp.D*U[k] + qp.c; qp.G*U[k] + qp.E*X[k+1] + qp.g - r_pos])
    end

    return lin_prob
end

function riccati_log_domain_qp_solve(qp::MarkovianQP, gen_qp::QP, x0)
    # Use the general QP form for the residual
    nz, n_eq, n_ineq = size(gen_qp.H, 1), size(gen_qp.A_eq, 1), size(gen_qp.A_ineq, 1)
    z_idx, λ_vec_idx, σ_vec_idx = 1:nz, nz .+ (1:n_eq), nz + n_eq .+ (1:n_ineq)
    
    σ_idx, λ_dyn_idx, λ_eq_idx, λ_ic_idx = [size(gen_qp.H, 1) + size(gen_qp.A_eq, 1) .+ σi for σi in qp.ineq_idx], [size(gen_qp.H, 1) + qp.nx .+ di for di in qp.dyn_idx], [size(gen_qp.H, 1) + qp.nx + qp.nx*qp.N .+ ei for ei in qp.eq_idx], size(gen_qp.H, 1) .+ (1:qp.nx)

    function kkt_residual(z, κ)
        # Pull out X, U, λ_ic, λ_dyn, λ_eq, σ from z (same pattern as kkt_step)
        X = [z[xi] for xi in qp.x_idx]
        U = [z[ui] for ui in qp.u_idx]
        λ_ic = z[λ_ic_idx]
        λ_dyn = [z[λi] for λi in λ_dyn_idx]
        λ_eq = [z[λi] for λi in λ_eq_idx]
        σ = [z[σi] for σi in σ_idx]
        μ = [retract(-σk, κ) for σk in σ]
        s = [retract(σk, κ) for σk in σ]

        # Stationarity residual, laid out by primal index (matches gen_qp.H ordering)
        r_stat = zeros(eltype(z), qp.nx*(qp.N + 1) + qp.nu*qp.N)

        # x_1: cost grad + IC multiplier + dynamics multiplier on outgoing edge
        r_stat[qp.x_idx[1]] = qp.Q*X[1] + qp.F*U[1] + qp.q + λ_ic + qp.A'*λ_dyn[1]

        # Interior states x_2 ... x_N: cost grad + Ap from prev dynamics, A from current
        # dynamics, C/E from prev step's equality/inequality blocks (which act on x_{k+1})
        for k in 2:qp.N
            r_stat[qp.x_idx[k]] = qp.Q*X[k] + qp.F*U[k] + qp.q +
                                  qp.Ap'*λ_dyn[k-1] + qp.A'*λ_dyn[k] +
                                  qp.C'*λ_eq[k-1] - qp.E'*μ[k-1]
        end

        # Terminal state x_{N+1}: terminal cost grad + last dynamics/eq/ineq contributions
        r_stat[qp.x_idx[qp.N+1]] = qp.Qf*X[qp.N+1] + qp.qf +
                                   qp.Ap'*λ_dyn[qp.N] +
                                   qp.C'*λ_eq[qp.N] - qp.E'*μ[qp.N]

        # Controls u_k: cost grad + dynamics/eq/ineq multipliers at step k
        for k in 1:qp.N
            r_stat[qp.u_idx[k]] = qp.R*U[k] + qp.F'*X[k] + qp.r +
                                  qp.B'*λ_dyn[k] + qp.D'*λ_eq[k] - qp.G'*μ[k]
        end

        # Equality residuals: [IC; dynamics; equality], same row order as gen_qp.A_eq
        r_ic = X[1] - x0
        r_dyn = zeros(eltype(z),qp.nx*qp.N)
        r_eq = zeros(eltype(z), qp.neq*qp.N)
        for k in 1:qp.N
            r_dyn[qp.dyn_idx[k]] = qp.A*X[k] + qp.B*U[k] + qp.Ap*X[k+1] + qp.b
            r_eq[qp.eq_idx[k]] = qp.C*X[k+1] + qp.D*U[k] + qp.c
        end

        # Inequality residuals with slack: E*x + G*u + g - s
        r_ineq = zeros(eltype(z),qp.nineq*qp.N)
        for k in 1:qp.N
            r_ineq[qp.ineq_idx[k]] = qp.E*X[k+1] + qp.G*U[k] + qp.g - s[k]
        end

        return [r_stat; r_ic; r_dyn; r_eq; r_ineq]
    end

    # Compute the step using serial riccati
    steps = []
    function kkt_step(z, r, κ)
        dr_dz = FD.jacobian(_z -> kkt_residual(_z, κ), z) # Just for checking conditioning of asym system

        # Compute step from serial riccati
        # Pull out X, U, λ_ic, λ_dyn, σ from z
        X = [z[xi] for xi in qp.x_idx]
        U = [z[ui] for ui in qp.u_idx]
        λ_ic = z[λ_ic_idx]
        λ_dyn = [z[λi] for λi in λ_dyn_idx]
        σ = [z[σi] for σi in σ_idx]

        # Construct linearized inequality QP which is an equality QP, solve it using riccati
        ineq_prob = linearize_Markovian_log_domain_QP(qp, X, U, λ_ic, λ_dyn, σ, κ)
        # ineq_terms = serial_recursion_eq(ineq_prob)
        ineq_terms = conditional_serial_recursion(ineq_prob)
        dX, dU = forwards_pass(ineq_prob, ineq_terms, x0 - X[1])

        # Construct dz
        dz = zeros(length(step.z))
        [dz[xi] = dX for (xi, dX) in zip(qp.x_idx, dX)]
        [dz[ui] = dU[1:nu] for (ui, dU) in zip(qp.u_idx, dU)]
        [dz[σi] = du[nu .+ (1:qp.nineq)] for (σi, du) in zip(σ_idx, dU)]
        [dz[λi] = du[nu + 2*qp.nineq .+ (1:nx)] for (λi, du) in zip(λ_dyn_idx, dU)]
        dz[ic_idx] = -(qp.Q*(X[1] + dX[1]) + qp.A'*(λ_dyn[1] + dz[λ_dyn_idx[1]]) + λ_ic)
        push!(steps, (z=copy(z), dz=dz, r=kkt_residual(z, κ), dr_dz=dr_dz, κ = κ))

        return dz, dr_dz, r
    end
    z_guess = zeros(nz + n_eq + n_ineq); 
    
    for i in 1:-1:-3
        κ = 10.0^i

        if i != 1
            z_guess[σ_vec_idx] = z_guess[σ_vec_idx] ./ 10 .- (κ * log(1 / 10))
        end
        residual(z) = kkt_residual(z, κ)
        step(z, r) = kkt_step(z, r, κ)
        kkt_res = residual(z_guess)
        @printf "iter = %d\tr = %1.2e\t%1.2e\n" -i+2 norm(kkt_res, Inf) κ
        z_guess = newton(residual, step, z_guess)
    end
    X_sol, U_sol = [z_guess[xi] for xi in qp.x_idx], [z_guess[ui] for ui in qp.u_idx]
    return X_sol, U_sol, steps
end



