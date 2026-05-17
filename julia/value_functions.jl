mutable struct ConditionalValueFunction
    # Define what knots this value function is between
    start_idx::Int
    end_idx::Int

    # Quadratic terms
    Q::Matrix{Float64}  # x by x term
    A::Matrix{Float64}  # x by λ term
    R::Matrix{Float64}  # λ by λ term
    Ap::Matrix{Float64} # λ by x+ term
    N::Matrix{Float64}  # x+ by x+ term TODO this is always 0, remove

    # Linear terms
    q::Vector{Float64} # x term
    r::Vector{Float64} # λ term

    # Constant term
    c::Float64
end

# From eq_constrained_qp_dual_problem
function init_value_functions(qp::RiccatiQP)
    v_funcs = []
    for k in 1:qp.N
        # Schur complement
        M_inv = [qp.R[k] qp.D[k]'; qp.D[k] 0*I]
        F_hat = [qp.F[k] qp.C[k]']
        B_hat = [qp.B[k] zeros(qp.nx, qp.neq)]
        c_hat = [qp.r[k]; qp.c[k]]

        MF_hat_T = M_inv \ F_hat'
        MB_hat_T = M_inv \ B_hat'

        # Quadratic terms
        Q = qp.Q[k] - F_hat*MF_hat_T
        A = qp.A[k] - F_hat*MB_hat_T
        R = -B_hat*MB_hat_T
        Ap = qp.Ap[k]
        N = zeros(qp.nx, qp.nx)

        # Linear terms
        q = qp.q[k] - MF_hat_T'*c_hat
        r = qp.b[k] - MB_hat_T'*c_hat

        # Constant term
        c = -0.5*c_hat'*(M_inv \ c_hat)

        push!(v_funcs, ConditionalValueFunction(
            k, k + 1,
            Q, A, R, Ap, N,
            q, r, c))
    end

    # Terminal value function
    push!(v_funcs, ConditionalValueFunction(
        qp.N + 1, qp.N + 2, # really ∞
        qp.Qf, zeros(qp.nx, qp.nx), zeros(qp.nx, qp.nx), zeros(qp.nx, qp.nx), zeros(qp.nx, qp.nx),
        qp.qf, zeros(qp.nx), 0
    ))

end

function combine_value_functions(V1::ConditionalValueFunction, V2::ConditionalValueFunction)
    @assert V1.end_idx == V2.start_idx
    M_inv = [V1.R V1.Ap; V1.Ap' V1.N + V2.Q]
    A1_hat = [V1.A; 0*V1.A]
    A2_hat_T = [0*V2.A'; V2.A']
    r_hat = [V1.r; V2.q]

    MA2_hat_T = M_inv \ A2_hat_T

    # Quadratic terms
    Q = V1.Q - A1_hat'*(M_inv \ A1_hat)
    A = -A1_hat'*MA2_hat_T
    R = V2.R - A2_hat_T'*MA2_hat_T
    Ap = V2.Ap
    N = V2.N 

    # Linear terms
    q = V1.q - (M_inv \ A1_hat)'*r_hat
    r = V2.r - (M_inv \ A2_hat_T)'*r_hat

    # Constant term
    c = V1.c + V2.c - 0.5*r_hat'*(M_inv \ r_hat)

    return ConditionalValueFunction(
        V1.start_idx, V2.end_idx,
        Q, A, R, Ap, N,
        q, r, c
    )
end

function compute_control_terms(qp::RiccatiQP, v::ConditionalValueFunction)
    nx, nu, neq = qp.nx, qp.nu, qp.neq
    k = v.start_idx - 1
    M = [qp.R[k] qp.D[k]' qp.B[k]' zeros(nu, nx)
            qp.D[k] zeros(neq, neq + nx) qp.C[k]
            qp.B[k] zeros(nx, neq + nx) qp.Ap[k]
            zeros(nx, nu) qp.C[k]' qp.Ap[k]' v.Q]
    A_bar = [zeros(nu + neq, nx); qp.A[k]; zeros(nx, nx)]
    b_bar = [qp.r[k]; qp.c[k]; qp.b[k]; v.q]

    K = -M\A_bar
    d = -M\b_bar

    return (K, d)
end