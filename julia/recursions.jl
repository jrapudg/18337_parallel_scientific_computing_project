
function serial_recursion(qp::RiccatiQP)
    terms = []
    nx, nu = qp.nx, qp.nu

    # Init terms
    P = qp.Qf
    p = qp.qf

    # Backwards pass
    for k in qp.N:-1:1
        # Build M, Ā, b̄
        M = [qp.R[k] qp.B[k]' zeros(nu, nx)
             qp.B[k] zeros(nx, nx) -I(nx)
             zeros(nx, nu) -I(nx) P]
        A_bar = [zeros(nu, nx); qp.A[k]; zeros(nx, nx)]
        b_bar = [zeros(nu); zeros(nx); p]

        # Compute K and d
        K = -M\A_bar
        d = -M\b_bar

        # Compute P and p
        P = qp.Q[k] + K'*M*K + K'*A_bar + A_bar'*K
        p = K'*(M*d + b_bar) + A_bar'*d

        push!(terms, (M=M, A_bar=A_bar, b_bar=b_bar, K=K, d=d, P=P, p=p))
    end

    return reverse(terms)
end

function serial_recursion_eq(qp::RiccatiQP)
    terms = []
    nx, nu, neq = qp.nx, qp.nu, qp.neq

    # Init terms
    P = qp.Qf
    p = qp.qf

    # Backwards pass
    for k in qp.N:-1:1
        # Build M, Ā, b̄
        M = [qp.R[k] qp.D[k]' qp.B[k]' zeros(nu, nx)
             qp.D[k] zeros(neq, neq + nx) qp.C[k]
             qp.B[k] zeros(nx, neq + nx) qp.Ap[k]
             zeros(nx, nu) qp.C[k]' qp.Ap[k]' P]
        A_bar = [zeros(nu + neq, nx); qp.A[k]; zeros(nx, nx)]
        b_bar = [qp.r[k]; qp.c[k]; qp.b[k]; p]

        # Compute K and d
        K = -M\A_bar
        d = -M\b_bar

        # Compute P and p
        P = qp.Q[k] + K'*M*K + K'*A_bar + A_bar'*K
        p = K'*(M*d + b_bar) + A_bar'*d + qp.q[k]

        push!(terms, (M=M, A_bar=A_bar, b_bar=b_bar, K=K, d=d, P=P, p=p))
    end

    return reverse(terms)
end

function conditional_serial_recursion(qp::RiccatiQP)
    one_step_v_funcs = init_value_functions(qp)

    # Recurse
    v_funcs = [one_step_v_funcs[end]] # Start with final v func
    for k = eq_prob.N:-1:1 # This can be done in parallel, but using serial first to check
        push!(v_funcs, combine_value_functions(one_step_v_funcs[k], v_funcs[end]))
    end
    reverse!(v_funcs)

    # Assemble terms
    terms = []
    for k = 1:qp.N
        (K, d) = compute_control_terms(qp, v_funcs[k + 1])
        push!(terms, (K=K, d=d, P=v_funcs[k].Q, p=v_funcs[k].q))
    end

    return terms
end

function forwards_pass(qp::RiccatiQP, terms, x0)
    X = [zeros(qp.nx) for _ in 1:qp.N+1]
    U = [zeros(qp.nu) for _ in 1:qp.N]
    X[1] = x0
    for k in 1:qp.N
        dep_vars = terms[k].K*X[k] + terms[k].d
        U[k] = dep_vars
        X[k + 1] = qp.A[k]*X[k] + qp.B[k]*U[k][1:qp.nu]
    end
    return X, U
end

function fhlqr(A, B, Q, R, Qf, N)
    P = [Matrix(Qf)]
    K = Vector{Matrix{Float64}}()
    for _ = 1:N
        push!(K, -(R .+ B' * P[end] * B) \ (B' * P[end] * A))
        push!(P, Q + A'P[end] * (A + B * K[end]))
    end
    return reverse(K), reverse(P)
end
