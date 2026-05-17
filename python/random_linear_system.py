from dataclasses import dataclass
from typing import List
 
import numpy as np
import scipy.sparse as sp
 
try:
    import clarabel
except ImportError:  # pragma: no cover
    clarabel = None
 
 
from scipy.sparse import rand as _sprandn
 
@dataclass
class LinearSystemProblem:
    """
    A random LQR/MPC problem description.
    """
    A: np.ndarray
    B: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    Qn: np.ndarray
    umin: np.ndarray
    umax: np.ndarray
    x0: np.ndarray
    xref: np.ndarray
    uref: np.ndarray
    N: int
 
 
@dataclass
class QPResult:
    """Result of solving the MPC QP."""
    H: sp.csc_matrix
    g: np.ndarray
    A_eq: sp.csc_matrix
    b_eq: np.ndarray
    A_ineq: sp.csc_matrix
    b_ineq: np.ndarray
    z_sol: np.ndarray
    X_sol: List[np.ndarray]
    U_sol: List[np.ndarray]
    x0: np.ndarray
    x_idx: List[np.ndarray]
    u_idx: List[np.ndarray]
    dyn_idx: List[np.ndarray]
    ic_idx: np.ndarray
    A: np.ndarray
    B: np.ndarray
    Q: np.ndarray
    R: np.ndarray
 
 
def check_controllability(A: np.ndarray, B: np.ndarray) -> None:
    """
    Assert that the pair (A, B) is controllable.
    """
    nx = A.shape[0]
    cols = []
    AiB = B.copy()
    cols.append(AiB)
    for _ in range(nx - 1):
        AiB = A @ AiB
        cols.append(AiB)
    P = np.hstack(cols)
    rank = np.linalg.matrix_rank(P)
    assert rank == nx, f"System is not controllable (rank={rank}, nx={nx})"
 
 
def create_random_linear_system(
    nx: int = 10,
    nu: int = 3,
    N: int = 10,
    density: float = 1.0,
    seed: int = 1,
) -> LinearSystemProblem:
    """Create a random linear dynamics system with equilibrium at 0.
    """
    assert nx % 2 == 0, "nx must be even"
    rng = np.random.default_rng(seed)
 
    # Random A with eigenvalues between -1.5 and 1.5
    # NOTE: `_sprandn` is `scipy.sparse.rand`, whose signature is
    # (m, n, density, format, dtype, rng), so we must pass the generator by
    # keyword. The result is sparse, so we densify for use with np.linalg.
    A = _sprandn(nx, nx, density=density, rng=rng).toarray()
    U, _S, Vt = np.linalg.svd(A)
    eigs = 3.0 * rng.random(nx) - 1.5
    A = U @ np.diag(eigs) @ Vt
    A = (A + A.T) / 2.0
 
    B = _sprandn(nx, nu, density=density, rng=rng).toarray()
    check_controllability(A, B)
 
    x0 = np.concatenate([np.ones(nx // 2), np.zeros(nx // 2)])
 
    Q = 1.0 * np.eye(nx)
    R = 0.1 * np.eye(nu)
    Qn = 1.0 * np.eye(nx)
 
    umin = -0.4 * np.ones(nu)
    umax = 0.4 * np.ones(nu)
 
    xref = np.zeros(nx)
    uref = np.zeros(nu)
 
    return LinearSystemProblem(
        A=A, B=B, Q=Q, R=R, Qn=Qn,
        umin=umin, umax=umax, x0=x0,
        xref=xref, uref=uref, N=N,
    )
 
def solve_qp(prob: LinearSystemProblem) -> QPResult:
    """
    Build and solve the finite-horizon MPC QP.
    """
    if clarabel is None:
        raise ImportError(
            "clarabel is not installed. Install it with `pip install clarabel`."
        )
 
    A, B, Q, R, Qn = prob.A, prob.B, prob.Q, prob.R, prob.Qn
    umin, umax = prob.umin, prob.umax
    N, x0 = prob.N, prob.x0
    nx, nu = A.shape[1], B.shape[1]
 
    # Problem indexing
    nz = nx * (N + 1) + nu * N
    x_idx = [np.arange((nx + nu) * k, (nx + nu) * k + nx) for k in range(N + 1)]
    u_idx = [np.arange((nx + nu) * k + nx, (nx + nu) * k + nx + nu) for k in range(N)]
 
    # Cost matrix
    H = np.zeros((nz, nz))
    g = np.zeros(nz)
    for k in range(N):
        H[np.ix_(x_idx[k], x_idx[k])] = Q
        H[np.ix_(u_idx[k], u_idx[k])] = R
    H[np.ix_(x_idx[-1], x_idx[-1])] = Qn
    H_csc = sp.csc_matrix(H) # Convert to sparse matrix column-major
 
    # I.C constraint
    A_ic = np.zeros((nx, nz))
    A_ic[np.arange(nx), x_idx[0]] = 1.0
 
    # Dynamics constraint
    dyn_idx = [np.arange(nx * k, nx * k + nx) for k in range(N)]
    A_dyn = np.zeros((nx * N, nz))
    I_nx = np.eye(nx)
    for k in range(N):
        A_dyn[np.ix_(dyn_idx[k], x_idx[k])] = A
        A_dyn[np.ix_(dyn_idx[k], u_idx[k])] = B
        A_dyn[np.ix_(dyn_idx[k], x_idx[k + 1])] = -I_nx
 
    # Control constraints (Ax + b >= 0)
    u_lim_idx = [np.arange(2 * nu * k, 2 * nu * k + 2 * nu) for k in range(N)]
    A_u_lim = np.zeros((2 * nu * N, nz))
    b_u_lim = np.zeros(2 * nu * N)
    I_nu = np.eye(nu)
    for k in range(N):
        A_u_lim[np.ix_(u_lim_idx[k], u_idx[k])] = np.vstack([I_nu, -I_nu])
        b_u_lim[u_lim_idx[k]] = np.concatenate([-umin, umax])
 
    # Solve using Clarabel (for ineq, it is -Ax + b >= 0)
    A_ic_sp = sp.csc_matrix(A_ic)
    A_dyn_sp = sp.csc_matrix(A_dyn)
    A_u_lim_sp = sp.csc_matrix(A_u_lim)
 
    A_qp = sp.vstack([A_ic_sp, A_dyn_sp, -A_u_lim_sp]).tocsc()
    b_qp = np.concatenate([x0, np.zeros(nx * N), b_u_lim])
 
    cones = [
        clarabel.ZeroConeT(nx),
        clarabel.ZeroConeT(nx * N),
        clarabel.NonnegativeConeT(2 * nu * N),
    ]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    solver = clarabel.DefaultSolver(H_csc, g, A_qp, b_qp, cones, settings)
    results = solver.solve()
    z_sol = np.asarray(results.x, dtype=float)
 
    X_sol = [z_sol[xi] for xi in x_idx]
    U_sol = [z_sol[ui] for ui in u_idx]
 
    # A_eq/b_eq are scaled by 100 to match the Julia return convention.
    A_eq = sp.vstack([A_ic_sp, A_dyn_sp]).tocsc() * 100.0
    b_eq = -np.concatenate([x0, np.zeros(nx * N)]) * 100.0
 
    return QPResult(
        H=H_csc,
        g=g,
        A_eq=A_eq,
        b_eq=b_eq,
        A_ineq=A_u_lim_sp,
        b_ineq=b_u_lim,
        z_sol=z_sol,
        X_sol=X_sol,
        U_sol=U_sol,
        x0=x0,
        x_idx=x_idx,
        u_idx=u_idx,
        dyn_idx=[d + (nz + nx) for d in dyn_idx],
        ic_idx=np.arange(nz, nz + nx),
        A=A, B=B, Q=Q, R=R,
    )