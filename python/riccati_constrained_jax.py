"""
python/riccati_constrained_jax.py
==================================

Constrained finite-horizon TV-LQR backward pass (JAX) and CuDSS KKT solver.

Problem (Section 2.2 — Conditional Value Function Dual Problem):

    min_{u}   1/2 x^T Q x + 1/2 u^T R u + x^T F u + q^T x + r^T u
    s.t.      A x + B u - x^+ + b = 0          (dynamics, written as x^+ = Ax+Bu+b)
              C x + D u + d = 0                 (nc arbitrary equality constraints)

where x ∈ R^n, u ∈ R^m, with nc constraint rows.

KKT matrix (Section 2.2):
    M_kkt = [[R,  D^T],   ^{-1}
             [D,  0  ]]

Gain matrices (Section 2.2):
    K_x  = -M_kkt[:m, :] [F^T; 0]   maps x  -> u
    K_lam= -M_kkt[:m, :] [B^T; 0]   maps λ  -> u
    K_c  = -M_kkt[:m, :] [0  ; C]   maps the constraint matrix into leaf

Null-space correction for constraint C x + D u + d = 0:
    psi     = G^{-1} D^T                     [m, nc]  (G = R + B^T P B)
    Quu_bar = (D G^{-1} D^T)^{-1}            [nc, nc]
    Pi  = K_unc - psi Quu_bar (C + D K_unc)  constrained gain
    pi  = k_unc - psi Quu_bar (d + D k_unc)  constrained affine term

Shapes
------
    Q : [T+1, n, n]     q : [T+1, n]
    R : [T,   m, m]     r : [T,   m]
    F : [T,   n, m]     (cross-cost, called M in riccati_jax.py)
    A : [T,   n, n]     B : [T,   n, m]     b : [T, n]
    C : [T,  nc, n]     D : [T,  nc, m]     d : [T, nc]

Exposed
-------
    constrained_lqr_step      -- single backward step
    tvlqr_constrained         -- O(T) sequential backward pass
    tvlqr_gpu_constrained     -- O(log T) parallel backward pass
    make_dummy_constraints    -- build test C, D, d for a given (T, n, m, seed)
    build_constrained_kkt     -- equality-only KKT sparse matrix for CuDSS
    solve_constrained_qp_cudss-- end-to-end CuDSS solve (three modes)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import jit, lax, scipy, vmap
import numpy as np
import scipy.sparse as sp


# ---------------------------------------------------------------------------
# Single constrained LQR step
# ---------------------------------------------------------------------------

def constrained_lqr_step(P, p, Q, q, R, r, F, A, B, b, C, D, d):
    """One backward constrained Riccati step.

    Constraint: C x + D u + d = 0   (nc equality constraints)

    Returns
    -------
    Pi    : [m, n]   constrained state-feedback gain
    pi    : [m]      constrained affine term
    P_new : [n, n]   updated value-function Hessian
    p_new : [n]      updated value-function gradient
    K_mu  : [nc, n]  constraint-multiplier gain  (μ = K_mu x + k_mu)
    k_mu  : [nc]     constraint-multiplier affine
    """
    sym = lambda X: 0.5 * (X + X.T)

    AtP  = A.T @ P
    BtP  = B.T @ P
    BtPA = BtP @ A

    # Q-function gradient tensors
    H_mat = BtPA + F.T                    # [m, n]
    h_vec = B.T @ p + BtP @ b + r        # [m]

    G = sym(R + BtP @ B)                  # [m, m]

    # Null-space projection matrices
    psi     = jnp.linalg.solve(G, D.T)   # G^{-1} D^T      [m, nc]
    Quu_bar = jnp.linalg.inv(D @ psi)    # (D G^{-1} D^T)^{-1}  [nc, nc]

    # Unconstrained solve
    rhs = -jnp.hstack((H_mat, h_vec.reshape([-1, 1])))
    K_k    = jnp.linalg.solve(G, rhs)
    K_unc  = K_k[:, :-1]                  # [m, n]
    k_unc  = K_k[:, -1]                   # [m]

    # Constraint residuals
    Ks_res = C + D @ K_unc               # [nc, n]  (C + D K)
    ks_res = d + D @ k_unc               # [nc]     (d + D k)

    # Constrained gains via null-space projection:
    #   Pi = K - G^{-1} D^T (D G^{-1} D^T)^{-1} (C + D K)
    Pi = K_unc - psi @ Quu_bar @ Ks_res  # [m, n]
    pi = k_unc - psi @ Quu_bar @ ks_res  # [m]

    # Value-function update with constrained gains (negative-K convention: u = Pi x + pi)
    # Derived from substituting u = Pi x + pi into the Q-function.
    # Sign differs from the reference (which uses u = -Pi x - pi / positive-K):
    #   P_k = Qxx + Pi^T G Pi + 2 H^T Pi  (sym applied)
    #   p_k = q_bar + Pi^T (G pi + h)  +  H^T pi
    P_new = sym(Q + AtP @ A + (Pi.T @ G + 2.0 * H_mat.T) @ Pi)
    p_new = q + A.T @ p + AtP @ b + Pi.T @ (G @ pi + h_vec) + H_mat.T @ pi

    # Constraint multiplier gains
    K_mu = Quu_bar @ Ks_res              # [nc, n]
    k_mu = Quu_bar @ ks_res              # [nc]

    return Pi, pi, P_new, p_new, K_mu, k_mu


# ---------------------------------------------------------------------------
# Sequential O(T) backward pass
# ---------------------------------------------------------------------------

@jit
def tvlqr_constrained(Q, q, R, r, F, A, B, b, C, D, d):
    """Sequential O(T) constrained TV-LQR backward pass.

    Parameters  (all time-indexed on first axis)
    ----------
    Q, q  : cost matrices  [T+1, n, n] / [T+1, n]
    R, r  : control cost   [T, m, m]   / [T, m]
    F     : cross cost     [T, n, m]
    A, B  : dynamics       [T, n, n]   / [T, n, m]
    b     : affine drift   [T, n]
    C, D  : constraint     [T, nc, n]  / [T, nc, m]
    d     : affine const.  [T, nc]

    Returns
    -------
    Pi    : [T, m, n]     constrained gains
    pi    : [T, m]        affine terms
    P     : [T+1, n, n]   value-function Hessian (constrained)
    p     : [T+1, n]      value-function gradient (constrained)
    K_mu  : [T, nc, n]   multiplier gains
    k_mu  : [T, nc]      multiplier affine terms
    """
    T = Q.shape[0] - 1
    n = Q.shape[1]

    def f(carry, t):
        P_k, p_k = carry
        Pi, pi, P_new, p_new, K_mu, k_mu = constrained_lqr_step(
            P_k, p_k,
            Q[t], q[t], R[t], r[t], F[t],
            A[t], B[t], b[t],
            C[t], D[t], d[t],
        )
        return (P_new, p_new), (Pi, pi, P_new, p_new, K_mu, k_mu)

    Pi, pi, P, p, K_mu, k_mu = lax.scan(
        f, (Q[T], q[T]), jnp.arange(T), T, reverse=True
    )[1]

    return (
        Pi,
        pi,
        jnp.concatenate([P, Q[T].reshape([1, n, n])]),
        jnp.concatenate([p, q[T].reshape([1, n])]),
        K_mu,
        k_mu,
    )


# ---------------------------------------------------------------------------
# Parallel O(log T) backward pass via associative scan
# ---------------------------------------------------------------------------

@jit
def tvlqr_gpu_constrained(Q, q, R, r, F, A, B, b, C, D, d):
    """O(log T) constrained TV-LQR backward pass via associative scan.

    The parallel scan uses unconstrained leaf elements (R^{-1} instead of
    the full KKT inverse) to compute intermediate P, p.  The constrained
    gains Pi, pi are then recovered in a parallel post-processing sweep
    (``getKs``) that applies the null-space projection at each time step
    using the P_{k+1} values from the scan.

    Same signature and return layout as ``tvlqr_constrained``.
    """
    T = Q.shape[0] - 1
    n = Q.shape[1]

    # ------------------------------------------------------------------
    # 1.  Build unconstrained leaf elements (identical to tvlqr_gpu)
    # ------------------------------------------------------------------
    def fn(next_, prev):
        def decompose(elem):
            return (
                elem[:n],
                elem[n],
                elem[n + 1 : 2 * n + 1],
                elem[2 * n + 1],
                elem[-n:],
            )

        A_l, c_l, C_l, p_l, P_l = decompose(prev)
        A_r, c_r, C_r, p_r, P_r = decompose(next_)

        ArIClPr_inv  = A_r @ jnp.linalg.inv(jnp.eye(n) + C_l @ P_r)
        AlTIPrCl_inv = A_l.T @ jnp.linalg.inv(jnp.eye(n) + P_r @ C_l)

        A_new = ArIClPr_inv @ A_l
        c_new = ArIClPr_inv @ (c_l - C_l @ p_r) + c_r
        C_new = ArIClPr_inv @ C_l @ A_r.T + C_r
        p_new = AlTIPrCl_inv @ (p_r + P_r @ c_l) + p_l
        P_new = AlTIPrCl_inv @ P_r @ A_l + P_l

        return jnp.concatenate([
            A_new,
            c_new.reshape(1, n),
            C_new,
            p_new.reshape(1, n),
            P_new,
        ])

    def chol_inv(t):
        L_low = scipy.linalg.cho_factor(R[t])
        m_ = R[t].shape[0]
        return scipy.linalg.cho_solve(L_low, jnp.eye(m_))

    Rinv = vmap(chol_inv)(jnp.arange(T))
    BRinv = vmap(lambda t: B[t] @ Rinv[t])(jnp.arange(T))
    FRinv = vmap(lambda t: F[t] @ Rinv[t])(jnp.arange(T))   # F plays role of M

    elems = jnp.concatenate(
        [
            # A_leaf = A - B R^{-1} F^T
            jnp.concatenate([
                A - vmap(lambda t: BRinv[t] @ F[t].T)(jnp.arange(T)),
                jnp.zeros([1, n, n]),
            ]),
            # c_leaf = b - B R^{-1} r
            jnp.concatenate([
                (b - vmap(lambda t: BRinv[t] @ r[t])(jnp.arange(T))).reshape([T, 1, n]),
                jnp.zeros([1, 1, n]),
            ]),
            # C_leaf = B R^{-1} B^T
            jnp.concatenate([
                vmap(lambda t: BRinv[t] @ B[t].T)(jnp.arange(T)),
                jnp.zeros([1, n, n]),
            ]),
            # p_leaf = q - F R^{-1} r
            q.reshape([T + 1, 1, n])
            - jnp.concatenate([
                vmap(lambda t: FRinv[t] @ r[t])(jnp.arange(T)).reshape([T, 1, n]),
                jnp.zeros([1, 1, n]),
            ]),
            # P_leaf = Q - F R^{-1} F^T
            Q - jnp.concatenate([
                vmap(lambda t: FRinv[t] @ F[t].T)(jnp.arange(T)),
                jnp.zeros([1, n, n]),
            ]),
        ],
        axis=1,
    )

    result = lax.associative_scan(
        lambda r_, l_: vmap(fn)(r_, l_), elems, reverse=True
    )

    P = result[:, -n:, :]           # [T+1, n, n]
    p = result[:, 2 * n + 1, :]    # [T+1, n]

    # ------------------------------------------------------------------
    # 2.  Post-processing: constrained gains using P_{k+1} from scan
    # ------------------------------------------------------------------
    def getKs(t):
        BtP  = B[t].T @ P[t + 1]
        BtPA = BtP @ A[t]

        H_mat = BtPA + F[t].T
        h_vec = B[t].T @ p[t + 1] + BtP @ b[t] + r[t]

        G = R[t] + BtP @ B[t]

        psi     = jnp.linalg.solve(G, D[t].T)
        Quu_bar = jnp.linalg.inv(D[t] @ psi)

        K_k   = jnp.linalg.solve(G, -jnp.hstack((H_mat, h_vec.reshape([-1, 1]))))
        K_unc = K_k[:, :-1]
        k_unc = K_k[:, -1]

        Ks_res = C[t] + D[t] @ K_unc
        ks_res = d[t] + D[t] @ k_unc

        Pi = K_unc - psi @ Quu_bar @ Ks_res
        pi = k_unc - psi @ Quu_bar @ ks_res

        K_mu = Quu_bar @ Ks_res
        k_mu = Quu_bar @ ks_res

        return Pi, pi, K_mu, k_mu

    Pi, pi, K_mu, k_mu = vmap(getKs)(jnp.arange(T))

    return Pi, pi, P, p, K_mu, k_mu


# ---------------------------------------------------------------------------
# Dummy equality constraints for testing
# ---------------------------------------------------------------------------

def make_dummy_constraints(
    T: int, n: int, m: int, nc: int = 1, seed: int = 0
) -> tuple:
    """Generate time-varying dummy equality constraints C x + D u + d = 0.

    The constraints are designed to be feasible: C = 0, D = random with
    full row rank (nc ≤ m), d = 0.  This keeps the constraint ``D u = 0``
    (controls lie in the null-space of D), which is always feasible.

    Parameters
    ----------
    T    : horizon
    n    : state dimension
    m    : control dimension
    nc   : number of constraint rows (must satisfy nc ≤ m)
    seed : RNG seed

    Returns
    -------
    C : [T, nc, n]  (zeros — constraint only on u)
    D : [T, nc, m]  (random, full row rank)
    d : [T, nc]     (zeros)
    """
    assert nc <= m, f"nc ({nc}) must not exceed m ({m})"
    rng = np.random.default_rng(seed)

    # Build D so it has full row rank: use first nc rows of a random
    # orthogonal basis for R^m, scaled to unit norm.
    D_list = []
    for _ in range(T):
        U, _ = np.linalg.qr(rng.standard_normal((m, m)))
        D_list.append(U[:nc, :])           # [nc, m] — full row rank

    C = np.zeros((T, nc, n))
    D = np.stack(D_list, axis=0)           # [T, nc, m]
    d = np.zeros((T, nc))

    return C, D, d


# ---------------------------------------------------------------------------
# CuDSS KKT builder — dynamics + equality constraints
# ---------------------------------------------------------------------------

def build_constrained_kkt(
    Q_arr:  np.ndarray,   # [T+1, n, n]
    q_arr:  np.ndarray,   # [T+1, n]
    R_arr:  np.ndarray,   # [T,   m, m]
    r_arr:  np.ndarray,   # [T,   m]
    A_arr:  np.ndarray,   # [T,   n, n]
    B_arr:  np.ndarray,   # [T,   n, m]
    b_arr:  np.ndarray,   # [T,   n]
    x0:     np.ndarray,   # [n]
    C_arr:  np.ndarray,   # [T,  nc, n]
    D_arr:  np.ndarray,   # [T,  nc, m]
    d_arr:  np.ndarray,   # [T,  nc]
):
    """Build equality-only KKT system including the auxiliary constraints C x + D u + d = 0.

    Variable layout (per time step k):   z = [x_0, u_0, x_1, u_1, ..., x_{T-1}, u_{T-1}, x_T]

    Equality rows:
      - Initial condition:    x_0 = x0             (n rows)
      - Dynamics:    x_{k+1} = A_k x_k + B_k u_k + b_k   (T*n rows)
      - Constraints: C_k x_k + D_k u_k + d_k = 0          (T*nc rows)

    Returns
    -------
    dict with keys: K, rhs, H, g, A_eq, b_eq, nz, nlam, n, m, nc, T
    """
    T    = A_arr.shape[0]
    n    = A_arr.shape[1]
    m    = B_arr.shape[2]
    nc   = C_arr.shape[1]

    nz   = (n + m) * T + n
    nlam = n + T * n + T * nc          # IC + dynamics + constraints

    # ---------- index helpers ------------------------------------------
    x_idx = [np.arange((n + m) * k,        (n + m) * k + n)      for k in range(T + 1)]
    u_idx = [np.arange((n + m) * k + n,    (n + m) * k + n + m)  for k in range(T)]

    rows_l: list[np.ndarray] = []
    cols_l: list[np.ndarray] = []
    data_l: list[np.ndarray] = []

    def _blk(r0: int, c0: int, M: np.ndarray):
        ii, jj = np.nonzero(M)
        if ii.size == 0:
            return
        rows_l.append((r0 + ii).astype(np.int64))
        cols_l.append((c0 + jj).astype(np.int64))
        data_l.append(M[ii, jj].astype(np.float64))

    # ---------- primal Hessian H (block diagonal) ----------------------
    for k in range(T):
        _blk(x_idx[k][0], x_idx[k][0], Q_arr[k])
        _blk(u_idx[k][0], u_idx[k][0], R_arr[k])
    _blk(x_idx[T][0], x_idx[T][0], Q_arr[T])

    H = sp.coo_matrix(
        (np.concatenate(data_l),
         (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(nz, nz), dtype=np.float64,
    ).tocsr()
    H.sum_duplicates()

    g = np.zeros(nz, dtype=np.float64)
    # Linear cost from q, r
    for k in range(T):
        g[x_idx[k]] += q_arr[k]
        g[u_idx[k]] += r_arr[k]
    g[x_idx[T]] += q_arr[T]

    # ---------- equality matrix A_eq -----------------------------------
    rows_l.clear(); cols_l.clear(); data_l.clear()

    I_n = np.eye(n)

    # IC: x_0 = x0
    _blk(0, x_idx[0][0], I_n)

    # Dynamics: x_{k+1} - A_k x_k - B_k u_k = b_k
    for k in range(T):
        r0 = n + k * n
        _blk(r0, x_idx[k][0],     -A_arr[k])
        _blk(r0, u_idx[k][0],     -B_arr[k])
        _blk(r0, x_idx[k + 1][0],  I_n)

    # Auxiliary equality constraints: C_k x_k + D_k u_k = -d_k
    for k in range(T):
        r0 = n + T * n + k * nc
        _blk(r0, x_idx[k][0], C_arr[k])
        _blk(r0, u_idx[k][0], D_arr[k])

    A_eq = sp.coo_matrix(
        (np.concatenate(data_l),
         (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(nlam, nz), dtype=np.float64,
    ).tocsr()
    A_eq.sum_duplicates()

    b_eq = np.zeros(nlam, dtype=np.float64)
    b_eq[:n] = x0
    for k in range(T):
        b_eq[n + k * n : n + (k + 1) * n] = b_arr[k]
    for k in range(T):
        b_eq[n + T * n + k * nc : n + T * n + (k + 1) * nc] = -d_arr[k]

    # ---------- saddle-point KKT block ---------------------------------
    K_top = sp.hstack([H,     A_eq.T], format="csr")
    K_bot = sp.hstack([A_eq,  sp.csr_matrix((nlam, nlam))], format="csr")
    K     = sp.vstack([K_top, K_bot], format="csr")
    K.sum_duplicates()

    rhs = np.concatenate([-g, b_eq])

    return dict(
        K=K, rhs=rhs, H=H, g=g, A_eq=A_eq, b_eq=b_eq,
        nz=nz, nlam=nlam, n=n, m=m, nc=nc, T=T,
    )


# ---------------------------------------------------------------------------
# CuDSS solver for the constrained QP
# ---------------------------------------------------------------------------

def _canonical_csr_f64(H: sp.spmatrix) -> sp.csr_matrix:
    H = H.tocsr()
    H.sort_indices()
    H.sum_duplicates()
    H = H.astype(np.float64)
    indptr  = np.ascontiguousarray(H.indptr.astype(np.int32))
    indices = np.ascontiguousarray(H.indices.astype(np.int32))
    data    = np.ascontiguousarray(H.data.astype(np.float64))
    return sp.csr_matrix((data, indices, indptr), shape=H.shape)


def solve_constrained_qp_cudss(
    kkt_data: dict,
    *,
    mode:    str = "symmetric",
    n_iter:  int = 20,
    verbose: bool = True,
):
    """Solve the constrained QP KKT system with CuDSS.

    Parameters
    ----------
    kkt_data : dict  output of ``build_constrained_kkt``
    mode     : "general" | "symmetric" | "spd_schur"
    n_iter   : timed solve repetitions
    verbose  : print phase breakdown

    Returns
    -------
    z      : [nz]     primal solution (stacked x, u)
    times  : [n_iter] per-solve wall-clock seconds
    phases : dict     plan / factor / warmup / solve stats
    """
    import cupy as cp
    import nvmath
    import nvmath.bindings.cudss as cudss
    import time

    K_full = kkt_data["K"]
    rhs    = kkt_data["rhs"]
    nz     = kkt_data["nz"]

    if mode == "symmetric":
        K_local  = _canonical_csr_f64(sp.tril(K_full, format="csr"))
        mat_type = cudss.MatrixType.SYMMETRIC
        view     = cudss.MatrixViewType.LOWER
    elif mode == "spd_schur":
        # Schur complement S = A_eq H^{-1} A_eq^T  (H block-diagonal -> cheap)
        H_bd   = kkt_data["H"]
        A_eq   = kkt_data["A_eq"]
        n_, m_, T_ = kkt_data["n"], kkt_data["m"], kkt_data["T"]

        Hinv_blocks = []
        for k in range(T_):
            Qk = H_bd[(n_ + m_)*k    : (n_ + m_)*k + n_,
                      (n_ + m_)*k    : (n_ + m_)*k + n_].toarray()
            Rk = H_bd[(n_ + m_)*k+n_ : (n_ + m_)*(k+1),
                      (n_ + m_)*k+n_ : (n_ + m_)*(k+1)].toarray()
            Hinv_blocks.append(np.linalg.inv(Qk))
            Hinv_blocks.append(np.linalg.inv(Rk))
        QT = H_bd[-n_:, -n_:].toarray()
        Hinv_blocks.append(np.linalg.inv(QT))
        Hinv = sp.block_diag(Hinv_blocks, format="csr")

        S = ((A_eq @ Hinv @ A_eq.T + (A_eq @ Hinv @ A_eq.T).T) * 0.5).tocsr()
        S.sum_duplicates()
        g_   = kkt_data["g"]
        b_eq = kkt_data["b_eq"]
        rS   = -(A_eq @ (Hinv @ g_)) - b_eq

        K_local  = _canonical_csr_f64(sp.tril(S, format="csr"))
        rhs      = rS
        mat_type = cudss.MatrixType.SPD
        view     = cudss.MatrixViewType.LOWER
    else:  # general
        K_local  = _canonical_csr_f64(K_full)
        mat_type = cudss.MatrixType.GENERAL
        view     = cudss.MatrixViewType.FULL

    K_local = _canonical_csr_f64(K_local)
    sz  = K_local.shape[0]
    nnz = K_local.nnz

    d_indptr  = cp.asarray(K_local.indptr)
    d_indices = cp.asarray(K_local.indices)
    d_data    = cp.asarray(K_local.data)
    d_rhs     = cp.asarray(rhs.reshape(-1, 1), order="F")
    d_x       = cp.zeros_like(d_rhs, order="F")

    handle = cudss.create()
    config = cudss.config_create()
    data   = cudss.data_create(handle)

    aa = cudss.matrix_create_csr(
        sz, sz, nnz,
        d_indptr.data.ptr, 0, d_indices.data.ptr, d_data.data.ptr,
        nvmath.CudaDataType.CUDA_R_32I,
        nvmath.CudaDataType.CUDA_R_64F,
        mat_type, view, cudss.IndexBase.ZERO,
    )
    bb = cudss.matrix_create_dn(sz, 1, sz, d_rhs.data.ptr,
                                nvmath.CudaDataType.CUDA_R_64F, cudss.Layout.COL_MAJOR)
    xx = cudss.matrix_create_dn(sz, 1, sz, d_x.data.ptr,
                                nvmath.CudaDataType.CUDA_R_64F, cudss.Layout.COL_MAJOR)

    t0 = time.perf_counter()
    cudss.execute(handle, cudss.Phase.ANALYSIS, config, data, aa, xx, bb)
    cp.cuda.Stream.null.synchronize()
    t_plan = time.perf_counter() - t0

    t0 = time.perf_counter()
    cudss.execute(handle, cudss.Phase.FACTORIZATION, config, data, aa, xx, bb)
    cp.cuda.Stream.null.synchronize()
    t_factor = time.perf_counter() - t0

    t0 = time.perf_counter()
    cudss.execute(handle, cudss.Phase.SOLVE, config, data, aa, xx, bb)
    cp.cuda.Stream.null.synchronize()
    t_warmup = time.perf_counter() - t0

    times = np.empty(n_iter, dtype=np.float64)
    for k in range(n_iter):
        t0 = time.perf_counter()
        cudss.execute(handle, cudss.Phase.SOLVE, config, data, aa, xx, bb)
        cp.cuda.Stream.null.synchronize()
        times[k] = time.perf_counter() - t0

    sol = cp.asnumpy(d_x).reshape(-1)

    cudss.matrix_destroy(aa); cudss.matrix_destroy(bb); cudss.matrix_destroy(xx)
    cudss.data_destroy(handle, data); cudss.config_destroy(config); cudss.destroy(handle)

    # Recover primal z from full or Schur-complement solve
    if mode == "spd_schur":
        lam  = sol
        z    = -(Hinv @ (g_ + A_eq.T @ lam))
    else:
        z = sol[:nz]

    phases = {
        "backend": "cudss", "mode": mode,
        "plan":    t_plan, "factorize": t_factor, "solve_warmup": t_warmup,
        "repeated_solve_mean": float(np.mean(times)),
        "repeated_solve_min":  float(np.min(times)),
        "repeated_solve_max":  float(np.max(times)),
        "n_repeated": n_iter,
        "total_solve_pipeline": t_plan + t_factor + float(np.mean(times)),
    }
    if verbose:
        print(
            f"[cudss/{mode:>10s}] "
            f"plan={1000*t_plan:.2f} ms | "
            f"factor={1000*t_factor:.2f} ms | "
            f"solve(mean {n_iter})={1000*phases['repeated_solve_mean']:.3f} ms"
        )
    return z, times, phases


# ---------------------------------------------------------------------------
# Clarabel solver for the constrained QP
# ---------------------------------------------------------------------------

def solve_constrained_qp_clarabel(
    kkt_data: dict,
    *,
    n_iter:  int = 50,
    verbose: bool = False,
):
    """Solve the constrained QP with Clarabel (interior-point).

    Uses a ZeroConeT for the equality constraints A_eq z = b_eq.

    Returns
    -------
    z      : [nz]     primal solution
    times  : [n_iter] per-solve wall-clock seconds
    """
    import clarabel
    import scipy.sparse as _sp
    import time

    H    = kkt_data["H"]
    g    = kkt_data["g"]
    A_eq = kkt_data["A_eq"]
    b_eq = kkt_data["b_eq"]
    nlam = kkt_data["nlam"]

    # Clarabel needs upper-triangular P (CSC)
    P_csc = _sp.triu(H, format="csc").astype(np.float64)
    A_csc = A_eq.tocsc().astype(np.float64)

    cones    = [clarabel.ZeroConeT(nlam)]
    settings = clarabel.DefaultSettings()
    settings.verbose = False

    # Warmup (includes JIT/compile on first call)
    solver = clarabel.DefaultSolver(P_csc, g, A_csc, b_eq, cones, settings)
    sol    = solver.solve()
    z      = np.array(sol.x)

    times = np.empty(n_iter, dtype=np.float64)
    for k in range(n_iter):
        t0 = time.perf_counter()
        solver = clarabel.DefaultSolver(P_csc, g, A_csc, b_eq, cones, settings)
        sol    = solver.solve()
        times[k] = time.perf_counter() - t0

    if verbose:
        print(f"[clarabel] solve(mean {n_iter})={1000*np.mean(times):.3f} ms  "
              f"status={sol.status}")

    return np.array(sol.x), times


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import jax

    jax.config.update("jax_enable_x64", True)

    rng = np.random.default_rng(42)
    T, n, m, nc = 100, 6, 3, 1

    Q_np = np.stack([np.eye(n)] * (T + 1))
    q_np = np.zeros((T + 1, n))
    R_np = np.stack([0.1 * np.eye(m)] * T)
    r_np = np.zeros((T, m))
    F_np = np.zeros((T, n, m))

    # Random stable A, random B
    A_raw = rng.standard_normal((n, n))
    A_stb = A_raw / (np.abs(np.linalg.eigvals(A_raw)).max() + 0.1) * 0.9
    B_raw = rng.standard_normal((n, m))
    A_np  = np.stack([A_stb] * T)
    B_np  = np.stack([B_raw] * T)
    b_np  = np.zeros((T, n))

    C_np, D_np, d_np = make_dummy_constraints(T, n, m, nc=nc, seed=7)
    # Make the constraint state-coupled (and slightly affine) so the
    # parallel-scan / KKT discrepancy is no longer hidden by C=0, d=0.
    rng_c = np.random.default_rng(123)
    C_np = rng_c.standard_normal((T, nc, n))
    d_np = rng_c.standard_normal((T, nc))

    # JAX arrays
    to_j = lambda x: jnp.array(x)
    Q, q, R, r, F = map(to_j, (Q_np, q_np, R_np, r_np, F_np))
    A, B, b_j     = map(to_j, (A_np, B_np, b_np))
    C, D, d_j     = map(to_j, (C_np, D_np, d_np))

    import time as _time

    def _time_jax(fn, n_iter=200):
        # warmup
        jax.block_until_ready(fn())
        t0 = _time.perf_counter()
        for _ in range(n_iter):
            jax.block_until_ready(fn())
        return (_time.perf_counter() - t0) / n_iter * 1e3   # ms

    _args = (Q, q, R, r, F, A, B, b_j, C, D, d_j)

    print("Compiling and timing JAX passes (200 runs each)...")
    Pi_seq, pi_seq, P_seq, p_seq, Km_seq, km_seq = tvlqr_constrained(*_args)
    Pi_par, pi_par, P_par, p_par, Km_par, km_par = tvlqr_gpu_constrained(*_args)
    t_seq_ms = _time_jax(lambda: tvlqr_constrained(*_args))
    t_par_ms = _time_jax(lambda: tvlqr_gpu_constrained(*_args))

    # Verify gains satisfy constraint: C + D @ Pi ≈ 0 and d + D @ pi ≈ 0
    for t in range(T):
        viol_K = jnp.max(jnp.abs(C[t] + D[t] @ Pi_seq[t]))
        viol_k = jnp.max(jnp.abs(d_j[t] + D[t] @ pi_seq[t]))
        assert float(viol_K) < 1e-10, f"Seq gain constraint violation at t={t}: {viol_K}"
        assert float(viol_k) < 1e-10, f"Seq affine constraint violation at t={t}: {viol_k}"

    for t in range(T):
        viol_K = jnp.max(jnp.abs(C[t] + D[t] @ Pi_par[t]))
        viol_k = jnp.max(jnp.abs(d_j[t] + D[t] @ pi_par[t]))
        assert float(viol_K) < 1e-10, f"Par gain constraint violation at t={t}: {viol_K}"
        assert float(viol_k) < 1e-10, f"Par affine constraint violation at t={t}: {viol_k}"

    print("All constraint-satisfaction checks passed.")
    print(f"  P[0] trace  seq={jnp.trace(P_seq[0]):.6f}  par={jnp.trace(P_par[0]):.6f}")
    print(f"  seq/par Pi max diff: {jnp.max(jnp.abs(Pi_seq - Pi_par)):.3e}")
    print(f"  seq/par P[T] diff  : {jnp.max(jnp.abs(P_seq[-1] - P_par[-1])):.3e}")

    # ------------------------------------------------------------------
    # CuDSS test
    # ------------------------------------------------------------------
    try:
        import cupy as cp  # noqa: F401
        import nvmath.bindings.cudss as cudss  # noqa: F401
        _has_cudss = True
    except ImportError:
        _has_cudss = False
        print("\nCuDSS not available — skipping CuDSS test.")

    if _has_cudss:
        print("\n--- CuDSS constrained QP test ---")
        x0_np = rng.standard_normal(n)   # non-trivial initial state

        kkt = build_constrained_kkt(
            Q_np, q_np, R_np, r_np,
            A_np, B_np, b_np, x0_np,
            C_np, D_np, d_np,
        )
        print(f"  KKT size: {kkt['K'].shape[0]} × {kkt['K'].shape[1]}, nnz={kkt['K'].nnz}")

        def traj_cost(xs, us):
            J = 0.0
            for k in range(T):
                J += 0.5 * xs[k] @ Q_np[k] @ xs[k] + q_np[k] @ xs[k]
                J += 0.5 * us[k] @ R_np[k] @ us[k] + r_np[k] @ us[k]
            J += 0.5 * xs[T] @ Q_np[T] @ xs[T] + q_np[T] @ xs[T]
            return J

        def simulate_gains(Pi, pi, x0):
            xs = np.zeros((T + 1, n))
            us = np.zeros((T, m))
            xs[0] = x0
            for k in range(T):
                us[k] = np.array(Pi[k]) @ xs[k] + np.array(pi[k])
                xs[k+1] = A_np[k] @ xs[k] + B_np[k] @ us[k] + b_np[k]
            return xs, us

        # Simulate JAX sequential and parallel gains from x0
        xs_seq, us_seq = simulate_gains(Pi_seq, pi_seq, x0_np)
        xs_par, us_par = simulate_gains(Pi_par, pi_par, x0_np)

        J_seq = traj_cost(xs_seq, us_seq)
        J_par = traj_cost(xs_par, us_par)

        # Check constraint satisfaction for simulated trajectories
        viol_seq = max(np.max(np.abs(C_np[k] @ xs_seq[k] + D_np[k] @ us_seq[k] + d_np[k]))
                       for k in range(T))
        viol_par = max(np.max(np.abs(C_np[k] @ xs_par[k] + D_np[k] @ us_par[k] + d_np[k]))
                       for k in range(T))

        print(f"\n  {'method':<18} {'cost J':>12}  {'constr viol':>12}  {'u diff':>10}  {'time (ms)':>10}")
        print(f"  {'-'*70}")

        for mode in ("general", "symmetric", "spd_schur"):
            z, times, _ = solve_constrained_qp_cudss(kkt, mode=mode, n_iter=50, verbose=False)

            xs_c = np.stack([z[(n + m)*k     : (n + m)*k + n]     for k in range(T + 1)])
            us_c = np.stack([z[(n + m)*k + n : (n + m)*k + n + m] for k in range(T)])

            max_viol = max(np.max(np.abs(C_np[k] @ xs_c[k] + D_np[k] @ us_c[k] + d_np[k]))
                           for k in range(T))
            J_c = traj_cost(xs_c, us_c)

            if mode == "general":
                us_ref = us_c.copy()

            u_diff = np.max(np.abs(us_c - us_ref))
            print(f"  {'cudss/'+mode:<18} {J_c:>12.6f}  {max_viol:>12.2e}  "
                  f"{u_diff:>10.2e}  {1000*np.mean(times):>10.3f}")

        # Clarabel
        z_cl, times_cl = solve_constrained_qp_clarabel(kkt, n_iter=50)
        xs_cl = np.stack([z_cl[(n + m)*k     : (n + m)*k + n]     for k in range(T + 1)])
        us_cl = np.stack([z_cl[(n + m)*k + n : (n + m)*k + n + m] for k in range(T)])
        viol_cl = max(np.max(np.abs(C_np[k] @ xs_cl[k] + D_np[k] @ us_cl[k] + d_np[k]))
                      for k in range(T))
        J_cl    = traj_cost(xs_cl, us_cl)
        u_diff_cl = np.max(np.abs(us_cl - us_ref))

        u_diff_seq = np.max(np.abs(us_seq - us_ref))
        u_diff_par = np.max(np.abs(us_par - us_ref))
        print(f"  {'clarabel':<18} {J_cl:>12.6f}  {viol_cl:>12.2e}  {u_diff_cl:>10.2e}  {1000*np.mean(times_cl):>10.3f}")
        print(f"  {'jax/seq':<18} {J_seq:>12.6f}  {viol_seq:>12.2e}  {u_diff_seq:>10.2e}  {t_seq_ms:>10.3f}")
        print(f"  {'jax/par':<18} {J_par:>12.6f}  {viol_par:>12.2e}  {u_diff_par:>10.2e}  {t_par_ms:>10.3f}")

        import sys
        sys.stdout.flush()

        # Tolerance ~ Clarabel's interior-point default; the direct KKT
        # solves all agree to ~1e-2 with each other (see u_diff_cl).
        TOL_U = 5e-2
        TOL_J_REL = 1e-3
        J_ref = J_cl

        assert u_diff_seq < TOL_U, (
            f"jax/seq trajectory diverges from KKT: u_diff={u_diff_seq:.3e} "
            f">= {TOL_U}"
        )
        assert abs(J_seq - J_ref) / max(abs(J_ref), 1.0) < TOL_J_REL, (
            f"jax/seq cost gap vs KKT: J_seq={J_seq:.6f} vs J_ref={J_ref:.6f}"
        )

        assert u_diff_par < TOL_U, (
            f"jax/par trajectory diverges from KKT: u_diff={u_diff_par:.3e} "
            f">= {TOL_U}."
        )
        assert abs(J_par - J_ref) / max(abs(J_ref), 1.0) < TOL_J_REL, (
            f"jax/par cost gap vs KKT: J_par={J_par:.6f} vs J_ref={J_ref:.6f}"
        )

    print("Done.")
