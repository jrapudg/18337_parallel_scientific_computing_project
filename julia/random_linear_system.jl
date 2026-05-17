using LinearAlgebra
using Random
using SparseArrays
using Clarabel

function create_random_linear_system(;nx=10, nu=3, N=10, density=1.0, seed=1)
    # random linear dynamics system with equilibrium at 0
    @assert nx % 2 == 0 "nx must be even"
    Random.seed!(seed)

    # code for generating random A with eigenvalues between -1.5 and 1.5
    A = Array(sprandn(nx, nx, density))
    U, S, Vt = svd(A)
    eigs = 3*rand(nx) .- 1.5
    A = U*Diagonal(eigs)*Vt
    A = (A + A')/2

    B = Array(sprandn(nx, nu, density))
    check_controllability(A, B)

    x0 = [1*ones(Int(nx/2)); zeros(Int(nx/2))]

    Q = 1.0*I(nx)
    R = 0.1*I(nu)
    Qn = 1.0*I(nx)

    umin = -0.4*ones(nu)
    umax = 0.4*ones(nu)

    xref = zeros(nx)
    uref = zeros(nu)
    return (A=A, B=B, Q=Q, R=R, Qn=Qn, umin=umin, umax=umax, x0=x0, xref=xref, uref=uref, N=N)
end

function check_controllability(A::AbstractMatrix, B::AbstractMatrix)
    nx = size(A, 1)
    P = hcat([A^i * B for i in 0:nx-1]...)

    @assert rank(P) == nx "System is not controllable"
    return nothing 
end

function solve_qp(prob) 
    A, B, Q, R, Qn = prob.A, prob.B, prob.Q, prob.R, prob.Qn
    umin, umax = prob.umin, prob.umax
    N, x0 = prob.N, prob.x0
    nx, nu = size(A, 2), size(B, 2)

    # Problem indexing
    nz = nx*(N + 1) + nu*N
    x_idx = [(nx + nu)*(k - 1) .+ (1:nx) for k in 1:N+1]
    u_idx = [(nx + nu)*(k - 1) + nx .+ (1:nu) for k in 1:N]

    # Cost matrix
    H = spzeros(nz, nz)
    g = zeros(nz)
    for k in 1:N
        H[x_idx[k], x_idx[k]] = Q
        H[u_idx[k], u_idx[k]] = R
    end
    H[x_idx[end], x_idx[end]] = Qn

    # I.C. constraint
    A_ic = spzeros(nx, nz)
    A_ic[:, x_idx[1]] = I(nx)

    # Dynamics constraint
    dyn_idx = [nx*(k - 1) .+ (1:nx) for k in 1:N]
    A_dyn = spzeros(nx*N, nz)
    for k in 1:N
        A_dyn[dyn_idx[k], x_idx[k]] = A
        A_dyn[dyn_idx[k], u_idx[k]] = B
        A_dyn[dyn_idx[k], x_idx[k+1]] = -I(nx)
    end

    # Control constraint (Ax + b >= 0)
    u_lim_idx = [2*nu*(k - 1) .+ (1:2*nu) for k in 1:N]
    A_u_lim = spzeros(2*nu*N, nz)
    b_u_lim = zeros(2*nu*N)
    for k in 1:N
        A_u_lim[u_lim_idx[k], u_idx[k]] = [I(nu); -I(nu)]
        b_u_lim[u_lim_idx[k]] = [-umin; umax]
    end

    # State constraints (Ax + b >= 0)
    # x_lim_idx = [2*(k - 1) .+ (1:2) for k in 1:N]
    # A_x_lim = spzeros(2*N, nz)
    # b_x_lim = zeros(2*N)
    # for k in 1:N
    #     A_x_lim[x_lim_idx[k], x_idx[k + 1]] = [0 1; 0 -1]
    #     b_x_lim[x_lim_idx[k]] = 3*ones(2)
    # end

    # Solve using Clarabel (for ineq, it is -Ax + b >= 0)
    A_qp = [A_ic; A_dyn; -A_u_lim;]
    b_qp = [x0; zeros(nx*N); b_u_lim;]
    cones = [Clarabel.ZeroConeT(nx), Clarabel.ZeroConeT(nx*N), Clarabel.NonnegativeConeT(2*nu*N)]#, Clarabel.NonnegativeConeT(2*N)]
    solver = Clarabel.Solver(H,g,A_qp,b_qp,cones)
    results = Clarabel.solve!(solver)

    X_sol, U_sol = [results.x[xi] for xi in x_idx], [results.x[ui] for ui in u_idx]

    return (H=H, g=g, A_eq = [A_ic; A_dyn]*100, b_eq = -[x0; zeros(nx*N)]*100,
            A_ineq = A_u_lim, b_ineq = b_u_lim,
            z_sol = results.x, X_sol=X_sol, U_sol=U_sol, x0=x0,
            x_idx=x_idx, u_idx=u_idx, dyn_idx=[d .+ (nz + nx) for d in dyn_idx], ic_idx = nz .+ (1:nx),
            A=A, B=B, Q=Q, R=R)
end