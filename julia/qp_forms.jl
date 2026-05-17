# Define general form for Markovian QP with inequalities
struct MarkovianQP
    # Costs
    Q::Matrix{Float64} # Quadratic on x
    R::Matrix{Float64} # Quadratic on u
    F::Matrix{Float64} # Quadratic on x and u
    Qf::Matrix{Float64} # Quadratic on final state
    q::Vector{Float64} # Linear on x
    r::Vector{Float64} # Linear on u
    qf::Vector{Float64} # Linear on final state

    # Dynamics constraints (Ax + Bu + Ap*xp + b = 0)
    A::Matrix{Float64}  
    B::Matrix{Float64}
    Ap::Matrix{Float64}
    b::Vector{Float64}

    # Equality constraints (Cx + Du + c = 0)
    C::Matrix{Float64}
    D::Matrix{Float64}
    c::Vector{Float64}

    # Inequality constraints (Ex + Gu + g >= 0)
    E::Matrix{Float64}
    G::Matrix{Float64}
    g::Vector{Float64}

    # Horizon and sizes
    N::Int
    nx::Int
    nu::Int
    neq::Int
    nineq::Int

    # Indexing helpers
    x_idx::Vector{Vector{Int}}
    u_idx::Vector{Vector{Int}}
    dyn_idx::Vector{Vector{Int}}
    eq_idx::Vector{Vector{Int}}
    ineq_idx::Vector{Vector{Int}}
end

function MarkovianQP(Q, R, F, Qf, q, r, qf, A, B, Ap, b, C, D, c, E, G, g, N)
    nx = size(Q, 1)
    nu = size(R, 1)
    neq = size(C, 1)
    nineq = size(E, 1)

    x_idx = [(nx + nu)*(k - 1) .+ (1:nx) for k in 1:N+1]
    u_idx = [(nx + nu)*(k - 1) + nx .+ (1:nu) for k in 1:N]
    dyn_idx = [nx*(k - 1) .+ (1:nx) for k in 1:N]
    eq_idx = [neq*(k - 1) .+ (1:neq) for k in 1:N]
    ineq_idx = [nineq*(k - 1) .+ (1:nineq) for k in 1:N]

    return MarkovianQP(Q, R, F, Qf, q, r, qf,
                       A, B, Ap, b, 
                       C, D, c, 
                       E, G, g,
                       N, nx, nu, neq, nineq,
                       x_idx, u_idx, dyn_idx, eq_idx, ineq_idx)
end

# Define general form for Riccati QP (no inequality constraints)
struct RiccatiQP
    # Costs
    Q::Vector{Matrix{Float64}} # Quadratic on x
    R::Vector{Matrix{Float64}} # Quadratic on u
    F::Vector{Matrix{Float64}} # Quadratic on x and u
    Qf::Matrix{Float64} # Quadratic on final state
    q::Vector{Vector{Float64}} # Linear on x
    r::Vector{Vector{Float64}} # Linear on u
    qf::Vector{Float64} # Linear on final state

    # Dynamics constraints (Ax + Bu + Ap*xp + b = 0)
    A::Vector{Matrix{Float64}}  
    B::Vector{Matrix{Float64}}
    Ap::Vector{Matrix{Float64}}
    b::Vector{Vector{Float64}}

    # Equality constraints (Cx + Du + c = 0)
    C::Vector{Matrix{Float64}}
    D::Vector{Matrix{Float64}}
    c::Vector{Vector{Float64}}

    # Horizon and sizes
    N::Int
    nx::Int
    nu::Int
    neq::Int

    # Indexing helpers
    x_idx::Vector{Vector{Int}}
    u_idx::Vector{Vector{Int}}
    dyn_idx::Vector{Vector{Int}}
    eq_idx::Vector{Vector{Int}}
end

function RiccatiQP(Q, R, F, Qf, q, r, qf, A, B, Ap, b, C, D, c, N)
    nx = size(Q, 1)
    nu = size(R, 1)
    neq = size(C, 1)

    x_idx = [(nx + nu)*(k - 1) .+ (1:nx) for k in 1:N+1]
    u_idx = [(nx + nu)*(k - 1) + nx .+ (1:nu) for k in 1:N]
    dyn_idx = [nx*(k - 1) .+ (1:nx) for k in 1:N]
    eq_idx = [neq*(k - 1) .+ (1:neq) for k in 1:N]

    return RiccatiQP([Q for _ in 1:N], [R for _ in 1:N], [F for _ in 1:N], Qf, [q for _ in 1:N], [r for _ in 1:N], qf,
                       [A for _ in 1:N], [B for _ in 1:N], [Ap for _ in 1:N], [b for _ in 1:N],
                       [C for _ in 1:N], [D for _ in 1:N], [c for _ in 1:N],
                       N, nx, nu, neq,
                       x_idx, u_idx, dyn_idx, eq_idx)
end

# Define general form for general QP (for Clarabal or OSQP)
struct QP
    H::SparseMatrixCSC{Float64, Int}
    g::Vector{Float64}
    A_eq::SparseMatrixCSC{Float64, Int}
    b_eq::Vector{Float64}
    A_ineq::SparseMatrixCSC{Float64, Int}
    b_ineq::Vector{Float64}
end

function QP(qp::MarkovianQP; x0 = zeros(qp.nx))
    nz = qp.nx*(qp.N + 1) + qp.nu*qp.N

    # Cost matrix
    H = spzeros(nz, nz)
    g = zeros(nz)
    for k in 1:qp.N
        H[qp.x_idx[k], qp.x_idx[k]] = qp.Q
        H[qp.x_idx[k], qp.u_idx[k]] = qp.F
        H[qp.u_idx[k], qp.x_idx[k]] = qp.F'
        H[qp.u_idx[k], qp.u_idx[k]] = qp.R

        g[qp.x_idx[k]] = qp.q
        g[qp.u_idx[k]] = qp.r
    end
    H[qp.x_idx[end], qp.x_idx[end]] = qp.Qf
    g[qp.x_idx[end]] = qp.qf

    # I.C. constraint
    A_ic = spzeros(qp.nx, nz)
    A_ic[:, qp.x_idx[1]] = I(qp.nx)
    b_ic = -x0;

    # Dynamics constraints (A_dyn*z + b_dyn = 0)
    A_dyn = spzeros(qp.nx*qp.N, nz)
    b_dyn = zeros(qp.nx*qp.N)
    for k in 1:qp.N
        A_dyn[qp.dyn_idx[k], qp.x_idx[k]] = qp.A
        A_dyn[qp.dyn_idx[k], qp.u_idx[k]] = qp.B
        A_dyn[qp.dyn_idx[k], qp.x_idx[k+1]] = qp.Ap

        b_dyn[qp.dyn_idx[k]] = qp.b
    end

    # Equality constraints (A_eq*z + b_eq = 0)
    A_eq = spzeros(qp.neq*qp.N, nz)
    b_eq = zeros(qp.neq*qp.N)
    for k in 1:qp.N
        A_eq[qp.eq_idx[k], qp.x_idx[k+1]] = qp.C
        A_eq[qp.eq_idx[k], qp.u_idx[k]] = qp.D
        b_eq[qp.eq_idx[k]] = qp.c
    end

    # Inequality constraints (A_ineq*z + b_ineq >= 0)
    A_ineq = spzeros(qp.nineq*qp.N, nz)
    b_ineq = zeros(qp.nineq*qp.N)
    for k in 1:qp.N
        A_ineq[qp.ineq_idx[k], qp.x_idx[k+1]] = qp.E
        A_ineq[qp.ineq_idx[k], qp.u_idx[k]] = qp.G
        b_ineq[qp.ineq_idx[k]] = qp.g
    end

    gen_qp = QP(H, g, [A_ic; A_dyn; A_eq], [b_ic; b_dyn; b_eq], A_ineq, b_ineq)

    # Solve using Clarabel (for ineq, it is -Ax + b >= 0)
    cones = [Clarabel.ZeroConeT(nx), Clarabel.ZeroConeT(nx*N), Clarabel.ZeroConeT(qp.neq*N), Clarabel.NonnegativeConeT(qp.nineq*N)]
    solver = Clarabel.Solver(H,g,-[gen_qp.A_eq; gen_qp.A_ineq],[gen_qp.b_eq; gen_qp.b_ineq],cones)
    results = Clarabel.solve!(solver)

    X_sol, U_sol = [results.x[xi] for xi in qp.x_idx], [results.x[ui] for ui in qp.u_idx]

    return gen_qp, X_sol, U_sol
end

function QP(qp::RiccatiQP; x0 = zeros(qp.nx))
    nz = qp.nx*(qp.N + 1) + qp.nu*qp.N

    # Cost matrix
    H = spzeros(nz, nz)
    g = zeros(nz)
    for k in 1:qp.N
        H[qp.x_idx[k], qp.x_idx[k]] = qp.Q[k]
        H[qp.x_idx[k], qp.u_idx[k]] = qp.F[k]
        H[qp.u_idx[k], qp.x_idx[k]] = qp.F[k]'
        H[qp.u_idx[k], qp.u_idx[k]] = qp.R[k]

        g[qp.x_idx[k]] = qp.q[k]
        g[qp.u_idx[k]] = qp.r[k]
    end
    H[qp.x_idx[end], qp.x_idx[end]] = qp.Qf
    g[qp.x_idx[end]] = qp.qf

    # I.C. constraint
    A_ic = spzeros(qp.nx, nz)
    A_ic[:, qp.x_idx[1]] = I(qp.nx)
    b_ic = -x0;

    # Dynamics constraints (A_dyn*z + b_dyn = 0)
    A_dyn = spzeros(qp.nx*qp.N, nz)
    b_dyn = zeros(qp.nx*qp.N)
    for k in 1:qp.N
        A_dyn[qp.dyn_idx[k], qp.x_idx[k]] = qp.A[k]
        A_dyn[qp.dyn_idx[k], qp.u_idx[k]] = qp.B[k]
        A_dyn[qp.dyn_idx[k], qp.x_idx[k+1]] = qp.Ap[k]

        b_dyn[qp.dyn_idx[k]] = qp.b[k]
    end

    # Equality constraints (A_eq*z + b_eq = 0)
    A_eq = spzeros(qp.neq*qp.N, nz)
    b_eq = zeros(qp.neq*qp.N)
    for k in 1:qp.N
        A_eq[qp.eq_idx[k], qp.x_idx[k+1]] = qp.C[k]
        A_eq[qp.eq_idx[k], qp.u_idx[k]] = qp.D[k]
        b_eq[qp.eq_idx[k]] = qp.c[k]
    end

    # Solve using Clarabel (for ineq, it is -Ax + b >= 0)
    A_qp = [-A_ic; -A_dyn; -A_eq]
    b_qp = [x0; b_dyn; b_eq]
    cones = [Clarabel.ZeroConeT(nx), Clarabel.ZeroConeT(nx*N), Clarabel.ZeroConeT(qp.neq*N)]
    solver = Clarabel.Solver(H,g,A_qp,b_qp,cones)
    results = Clarabel.solve!(solver)

    X_sol, U_sol = [results.x[xi] for xi in qp.x_idx], [results.x[ui] for ui in qp.u_idx]

    return QP(H, g, [A_ic; A_dyn; A_eq], [b_ic; b_dyn; b_eq], zeros(0, nz), zeros(0)), X_sol, U_sol

end