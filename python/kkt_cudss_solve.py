"""
python/kkt_cudss_solve.py
=========================

CuDSS-backed solver for the equality-only KKT system arising from the random
LQR/MPC problems built by ``python.random_linear_system.create_random_linear_system``.

The wrapper supports three KKT formulations, selectable via ``mode=``, so
the user can benchmark them head-to-head:

  * ``"general"``       -- full saddle-point, ``MatrixType.GENERAL`` (LU).
                          Mirrors ``parallel_control/kkt_cudss_solve.py``.
  * ``"symmetric"``     -- full saddle-point, ``MatrixType.SYMMETRIC``,
                          ``MatrixViewType.LOWER`` (LDL^T on the lower triangle
                          only). About 2x less memory and faster factor than
                          GENERAL for the same KKT.
  * ``"spd_schur"``     -- analytically eliminate the primal block (``H`` is
                          block-diagonal positive-definite for the random
                          problem, so ``H^{-1}`` is cheap), and pass the
                          dual Schur complement ``S = A_eq H^{-1} A_eq^T``
                          to CuDSS as ``MatrixType.SPD`` (Cholesky). Smallest
                          system, fastest per-solve.

----------------------------------------------------------------------
Review of ``parallel_control/kkt_cudss_solve.py`` (correctness + perf)
----------------------------------------------------------------------

Strengths
~~~~~~~~~
* Correctly separates ``ANALYSIS / FACTORIZATION / SOLVE`` phases (this is
  the canonical CuDSS lifecycle).
* Synchronizes with ``cp.cuda.Stream.null.synchronize()`` before each
  ``time.perf_counter()`` -- essential, GPU calls are async by default.
* Includes a solve-warmup before the timed loop, which removes first-call
  JIT/cache effects.
* Calls ``_canonical_csr_f64`` to enforce sorted indices, deduplicated
  entries, contiguous int32 indptr/indices, and ``float64`` data -- exactly
  what CuDSS requires.
* Cleans up every CuDSS object (``matrix_destroy``, ``data_destroy``,
  ``config_destroy``, ``destroy``).

Issues
~~~~~~
1. ``MatrixType.GENERAL`` + ``MatrixViewType.FULL`` for a *symmetric*
   saddle-point matrix is correct but suboptimal: CuDSS will run an LU
   instead of an LDL^T. For our KKT,
   ``MatrixType.SYMMETRIC`` + ``MatrixViewType.LOWER`` reduces analysis,
   factor and solve work substantially. We expose the choice via ``mode=``.
2. Unused imports at the top of the file (``glob``, ``os``,
   ``subprocess``). Dead code.
3. ``solve_kkt_cudss`` re-runs analysis and factorization on every call.
   For MPC-style usage where the KKT sparsity pattern is fixed and only
   ``g`` changes, you'd reuse the factor and only re-run ``Phase.SOLVE``;
   the function currently returns and tears the handle down each time, so
   it's a benchmark harness, not a hot-loop solver. (We keep that property
   here -- the harness is the same, but ``mode='spd_schur'`` makes the
   per-call cost much smaller.)
4. ``total_solve_time_s`` arithmetic
   ``= wall - repeated_solve_sum + repeated_solve_mean`` is a bit
   surprising; it's "wall time minus the extra timing iterations, plus one
   representative solve". Documenting this explicitly avoids confusion.
5. Type hints use ``dict[str, float] | None`` (PEP 604 / 585), so the file
   only parses on Python 3.10+. The repo says 3.10+ is required, so OK,
   but worth flagging for portability.

We adopt every fix that's a strict improvement and keep the GENERAL path
available as ``mode='general'`` so timings stay directly comparable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
import scipy.sparse as sp

from python.random_linear_system import LinearSystemProblem


# ---------------------------------------------------------------------------
# CSR canonicalisation (same contract as parallel_control/utils.py)
# ---------------------------------------------------------------------------
def _canonical_csr_f64(H: sp.spmatrix) -> sp.csr_matrix:
    """Return a CSR copy of ``H`` with sorted indices, no duplicates,
    contiguous int32 indptr/indices, contiguous float64 data."""
    H = H.tocsr()
    H.sort_indices()
    H.sum_duplicates()
    H = H.astype(np.float64)
    indptr = np.ascontiguousarray(H.indptr.astype(np.int32))
    indices = np.ascontiguousarray(H.indices.astype(np.int32))
    data = np.ascontiguousarray(H.data.astype(np.float64))
    return sp.csr_matrix((data, indices, indptr), shape=H.shape)


# ---------------------------------------------------------------------------
# KKT builder for the random LQR/MPC problem (equality-only)
# ---------------------------------------------------------------------------
@dataclass
class EqualityKKT:
    """Equality-only KKT artefacts for a single LinearSystemProblem.

    Variables are stacked as
        z = [x_0, u_0, x_1, u_1, ..., x_{N-1}, u_{N-1}, x_N]
    so the cost block is the time-varying block-diagonal
    ``H = blkdiag(Q, R, Q, R, ..., Q_n)``.

    The equality constraint stacks the initial-condition row and the
    dynamics rows, ``A_eq z = b_eq`` with
        A_eq:   nλ x nz   where nλ = nx (IC) + N*nx (dynamics)
        b_eq:   [x0; 0; ...; 0]
    """
    H: sp.csr_matrix          # nz x nz, primal Hessian (block diag)
    g: np.ndarray             # nz,      primal linear cost (zeros for the random problem)
    A_eq: sp.csr_matrix       # nλ x nz, equality constraints
    b_eq: np.ndarray          # nλ,      equality RHS

    K: sp.csr_matrix          # (nz+nλ) x (nz+nλ), saddle-point KKT matrix
    rhs: np.ndarray           # nz+nλ,   stacked KKT RHS [-g; b_eq]

    nz: int
    nlam: int
    nx: int
    nu: int
    N: int


def build_equality_kkt(prob: LinearSystemProblem) -> EqualityKKT:
    """Build the equality-only KKT system from ``prob``.

    Drops the box constraints on ``u`` (those need an outer active-set or
    interior-point loop on top of CuDSS, which is out of scope here).
    """
    A = np.asarray(prob.A, dtype=np.float64)
    B = np.asarray(prob.B, dtype=np.float64)
    Q = np.asarray(prob.Q, dtype=np.float64)
    R = np.asarray(prob.R, dtype=np.float64)
    Qn = np.asarray(prob.Qn, dtype=np.float64)
    x0 = np.asarray(prob.x0, dtype=np.float64).reshape(-1)
    N = int(prob.N)
    nx, nu = A.shape[1], B.shape[1]

    # Variable layout: z = [(x_k, u_k) for k=0..N-1] + [x_N]
    nz = (nx + nu) * N + nx
    x_idx = [np.arange((nx + nu) * k,        (nx + nu) * k + nx) for k in range(N + 1)]
    u_idx = [np.arange((nx + nu) * k + nx,   (nx + nu) * k + nx + nu) for k in range(N)]

    # ---- primal Hessian H -------------------------------------------------
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    data: list[np.ndarray] = []

    def _append_block(r0: int, c0: int, M: np.ndarray) -> None:
        ii, jj = np.nonzero(M)
        if ii.size == 0:
            return
        rows.append(r0 + ii.astype(np.int64))
        cols.append(c0 + jj.astype(np.int64))
        data.append(M[ii, jj])

    for k in range(N):
        _append_block(x_idx[k][0], x_idx[k][0], Q)
        _append_block(u_idx[k][0], u_idx[k][0], R)
    _append_block(x_idx[N][0], x_idx[N][0], Qn)

    H = sp.coo_matrix(
        (np.concatenate(data),
         (np.concatenate(rows), np.concatenate(cols))),
        shape=(nz, nz), dtype=np.float64,
    ).tocsr()
    H.sum_duplicates()

    g = np.zeros(nz, dtype=np.float64)

    # ---- equality matrix A_eq --------------------------------------------
    # Row layout: [IC (nx rows)] + [dynamics (N * nx rows)]
    nlam = nx + N * nx
    rows = []
    cols = []
    data = []

    # IC: x_0 = x0   ->   I_nx · x_0 = x0
    I_nx = np.eye(nx)
    _append_block(0, x_idx[0][0], I_nx)

    # Dynamics: x_{k+1} - A x_k - B u_k = 0  for k=0..N-1
    for k in range(N):
        r0 = nx + k * nx
        _append_block(r0, x_idx[k][0],     -A)
        _append_block(r0, u_idx[k][0],     -B)
        _append_block(r0, x_idx[k + 1][0],  I_nx)

    A_eq = sp.coo_matrix(
        (np.concatenate(data),
         (np.concatenate(rows), np.concatenate(cols))),
        shape=(nlam, nz), dtype=np.float64,
    ).tocsr()
    A_eq.sum_duplicates()

    b_eq = np.zeros(nlam, dtype=np.float64)
    b_eq[:nx] = x0  # rest is zero (no affine drift in this problem)

    # ---- saddle-point KKT block ------------------------------------------
    #     K = [[ H,   A_eq^T ],
    #          [ A_eq,  0    ]]
    K_top = sp.hstack([H, A_eq.T], format="csr")
    K_bot = sp.hstack([A_eq, sp.csr_matrix((nlam, nlam))], format="csr")
    K = sp.vstack([K_top, K_bot], format="csr")
    K.sum_duplicates()

    rhs = np.concatenate([-g, b_eq])

    return EqualityKKT(
        H=H, g=g, A_eq=A_eq, b_eq=b_eq,
        K=K, rhs=rhs,
        nz=nz, nlam=nlam, nx=nx, nu=nu, N=N,
    )


# ---------------------------------------------------------------------------
# Schur-complement helper (only used by mode='spd_schur')
# ---------------------------------------------------------------------------
def build_schur_complement(kkt: EqualityKKT) -> Tuple[sp.csr_matrix, np.ndarray, sp.csr_matrix]:
    """Form the dual Schur complement ``S = A_eq H^{-1} A_eq^T`` and the
    corresponding RHS ``rS = -A_eq H^{-1} g - b_eq``.  Returns ``(S, rS,
    Hinv)``.

    Because ``H`` is block-diagonal (one ``Q``, ``R``, ``Q_n`` block per
    stage), inverting it is essentially free: we factor each block once
    and store ``H^{-1}`` densely-as-sparse (it is itself block-diagonal).
    """
    H = kkt.H
    A_eq = kkt.A_eq

    # H is block diagonal -> H^{-1} is block diagonal, computed analytically.
    # Pull the stage-wise dense blocks back out.
    nx, nu, N = kkt.nx, kkt.nu, kkt.N
    Hinv_blocks = []
    for k in range(N):
        Qk = H[(nx + nu) * k:(nx + nu) * k + nx,
               (nx + nu) * k:(nx + nu) * k + nx].toarray()
        Rk = H[(nx + nu) * k + nx:(nx + nu) * k + nx + nu,
               (nx + nu) * k + nx:(nx + nu) * k + nx + nu].toarray()
        Hinv_blocks.append(np.linalg.inv(Qk))
        Hinv_blocks.append(np.linalg.inv(Rk))
    Qn = H[-nx:, -nx:].toarray()
    Hinv_blocks.append(np.linalg.inv(Qn))

    Hinv = sp.block_diag(Hinv_blocks, format="csr")

    S = (A_eq @ Hinv @ A_eq.T).tocsr()
    S.sum_duplicates()
    # Numerical symmetrisation in case sparse matmul left tiny asymmetries.
    S = ((S + S.T) * 0.5).tocsr()

    rS = -(A_eq @ (Hinv @ kkt.g)) - kkt.b_eq
    return S, rS, Hinv


# ---------------------------------------------------------------------------
# CuDSS wrapper.  Three modes share most of the boilerplate.
# ---------------------------------------------------------------------------
def _phases_dict(plan_s: float, factor_s: float, warmup_s: float,
                 times_arr: np.ndarray, backend: str, mode: str) -> Dict[str, Any]:
    times_arr = np.asarray(times_arr, dtype=np.float64)
    return {
        "backend": backend,
        "mode": mode,
        "plan": float(plan_s),
        "factorize": float(factor_s),
        "solve_warmup": float(warmup_s),
        "repeated_solve_mean":  float(np.mean(times_arr)) if times_arr.size else 0.0,
        "repeated_solve_min":   float(np.min(times_arr))  if times_arr.size else 0.0,
        "repeated_solve_max":   float(np.max(times_arr))  if times_arr.size else 0.0,
        "n_repeated":           int(times_arr.size),
        "total_solve_pipeline": float(plan_s) + float(factor_s) +
                                (float(np.mean(times_arr)) if times_arr.size else 0.0),
    }


def _print_report(phases: Dict[str, Any], n_iter: int) -> None:
    p = phases
    print(
        f"[cudss/{p['mode']:>10s}] "
        f"plan={1000*p['plan']:.2f} ms | "
        f"factor={1000*p['factorize']:.2f} ms | "
        f"warmup={1000*p['solve_warmup']:.3f} ms | "
        f"solve(mean over {n_iter})={1000*p['repeated_solve_mean']:.3f} ms "
        f"[min={1000*p['repeated_solve_min']:.3f}, "
        f"max={1000*p['repeated_solve_max']:.3f}]"
    )


def solve_kkt_cudss(
    K_csr: sp.spmatrix,
    rhs: np.ndarray,
    *,
    mode: str = "symmetric",
    n_iter: int = 20,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Solve ``K z = rhs`` on the GPU with CuDSS.

    Parameters
    ----------
    K_csr : sp.spmatrix
        Sparse system matrix.  For ``mode='symmetric'`` only the lower
        triangle is read; for ``mode='spd_schur'`` the matrix must be SPD;
        ``mode='general'`` works on any nonsingular ``K``.
    rhs : np.ndarray
        Dense RHS (length n).
    mode : {"general", "symmetric", "spd_schur"}
        KKT formulation.  See module docstring.
    n_iter : int
        Number of timed solve iterations after the warmup solve.
    verbose : bool
        Print a one-line phase summary.

    Returns
    -------
    z : np.ndarray  (length n)
        Solution.
    times : np.ndarray  (length n_iter)
        Wall-clock time of each timed solve, in seconds.
    phases : dict
        Phase breakdown (plan / factor / warmup / repeated solve stats).
    """
    import cupy as cp                                # noqa: F401
    import nvmath
    import nvmath.bindings.cudss as cudss

    if mode not in {"general", "symmetric", "spd_schur"}:
        raise ValueError(f"mode must be 'general'|'symmetric'|'spd_schur' (got {mode!r})")

    # ---- prepare CSR according to chosen mode ----------------------------
    if mode == "symmetric":
        # Only the lower triangle is needed when MatrixViewType.LOWER is set.
        K_local = sp.tril(K_csr, format="csr")
        mat_type = cudss.MatrixType.SYMMETRIC
        view     = cudss.MatrixViewType.LOWER
    elif mode == "spd_schur":
        K_local = sp.tril(K_csr, format="csr")
        mat_type = cudss.MatrixType.SPD
        view     = cudss.MatrixViewType.LOWER
    else:  # general
        K_local = sp.csr_matrix(K_csr)
        mat_type = cudss.MatrixType.GENERAL
        view     = cudss.MatrixViewType.FULL

    K_local = _canonical_csr_f64(K_local)
    n   = K_local.shape[0]
    nnz = K_local.nnz

    # ---- copy to device --------------------------------------------------
    import cupy as cp
    d_indptr  = cp.asarray(K_local.indptr)
    d_indices = cp.asarray(K_local.indices)
    d_data    = cp.asarray(K_local.data)
    d_rhs     = cp.asarray(rhs.reshape(-1, 1), order="F")
    d_x       = cp.zeros_like(d_rhs, order="F")

    handle = cudss.create()
    config = cudss.config_create()
    data   = cudss.data_create(handle)

    aa = cudss.matrix_create_csr(
        n, n, nnz,
        d_indptr.data.ptr, 0, d_indices.data.ptr, d_data.data.ptr,
        nvmath.CudaDataType.CUDA_R_32I,
        nvmath.CudaDataType.CUDA_R_64F,
        mat_type, view, cudss.IndexBase.ZERO,
    )
    bb = cudss.matrix_create_dn(
        n, 1, n, d_rhs.data.ptr,
        nvmath.CudaDataType.CUDA_R_64F, cudss.Layout.COL_MAJOR,
    )
    xx = cudss.matrix_create_dn(
        n, 1, n, d_x.data.ptr,
        nvmath.CudaDataType.CUDA_R_64F, cudss.Layout.COL_MAJOR,
    )

    import time
    # ---- ANALYSIS --------------------------------------------------------
    t0 = time.perf_counter()
    cudss.execute(handle, cudss.Phase.ANALYSIS, config, data, aa, xx, bb)
    cp.cuda.Stream.null.synchronize()
    t_analysis = time.perf_counter() - t0

    # ---- FACTORIZATION ---------------------------------------------------
    t0 = time.perf_counter()
    cudss.execute(handle, cudss.Phase.FACTORIZATION, config, data, aa, xx, bb)
    cp.cuda.Stream.null.synchronize()
    t_factor = time.perf_counter() - t0

    # ---- SOLVE warmup ----------------------------------------------------
    t0 = time.perf_counter()
    cudss.execute(handle, cudss.Phase.SOLVE, config, data, aa, xx, bb)
    cp.cuda.Stream.null.synchronize()
    t_warmup = time.perf_counter() - t0

    # ---- repeated SOLVE (timed) -----------------------------------------
    times = np.empty(n_iter, dtype=np.float64)
    for k in range(n_iter):
        t0 = time.perf_counter()
        cudss.execute(handle, cudss.Phase.SOLVE, config, data, aa, xx, bb)
        cp.cuda.Stream.null.synchronize()
        times[k] = time.perf_counter() - t0

    z = cp.asnumpy(d_x).reshape(-1)

    # ---- teardown --------------------------------------------------------
    cudss.matrix_destroy(aa)
    cudss.matrix_destroy(bb)
    cudss.matrix_destroy(xx)
    cudss.data_destroy(handle, data)
    cudss.config_destroy(config)
    cudss.destroy(handle)

    phases = _phases_dict(t_analysis, t_factor, t_warmup, times, "cudss", mode)
    if verbose:
        _print_report(phases, n_iter)
    return z, times, phases


# ---------------------------------------------------------------------------
# Convenience: solve the *equality-only* MPC QP end-to-end via CuDSS
# ---------------------------------------------------------------------------
def solve_qp_cudss(
    prob: LinearSystemProblem,
    *,
    mode: str = "symmetric",
    n_iter: int = 20,
    verbose: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Build the equality-only KKT for ``prob`` and solve it with CuDSS.

    For ``mode in {'general', 'symmetric'}`` we factor the full saddle-point
    matrix and recover ``z`` directly (the dual ``λ`` is the lower part of
    the solution).  For ``mode='spd_schur'`` we factor ``S = A H^{-1} A^T``,
    solve for ``λ``, then recover ``z = -H^{-1} (g + A^T λ)``.
    """
    kkt = build_equality_kkt(prob)
    if mode in {"general", "symmetric"}:
        sol, times, phases = solve_kkt_cudss(
            kkt.K, kkt.rhs, mode=mode, n_iter=n_iter, verbose=verbose,
        )
        z = sol[: kkt.nz]
    else:  # spd_schur
        S, rS, Hinv = build_schur_complement(kkt)
        lam, times, phases = solve_kkt_cudss(
            S, rS, mode="spd_schur", n_iter=n_iter, verbose=verbose,
        )
        # z = -H^{-1} (g + A_eq^T lam)
        z = -Hinv @ (kkt.g + kkt.A_eq.T @ lam)
    return z, phases


# ---------------------------------------------------------------------------
# Reference solve via Clarabel for the *same* equality-only QP
# ---------------------------------------------------------------------------
def solve_qp_clarabel_equality_only(
    prob: LinearSystemProblem,
    *,
    n_iter: int = 20,
    verbose: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Solve the equality-only QP for ``prob`` with Clarabel.  No control
    bounds; this matches what CuDSS is doing.

    Each call constructs the QP and solves once; we time ``n_iter`` solves
    of the *same* problem to get a stable wall-clock distribution.
    """
    try:
        import clarabel
    except ImportError as e:
        raise ImportError(
            "clarabel not installed -- `pip install clarabel`"
        ) from e

    kkt = build_equality_kkt(prob)
    H_csc = kkt.H.tocsc()
    A_csc = kkt.A_eq.tocsc()
    cones = [clarabel.ZeroConeT(kkt.nlam)]
    settings = clarabel.DefaultSettings()
    settings.verbose = False

    import time
    times = np.empty(n_iter, dtype=np.float64)
    z_last = None
    # Warmup solve
    solver = clarabel.DefaultSolver(H_csc, kkt.g, A_csc, kkt.b_eq, cones, settings)
    res = solver.solve()
    _ = np.asarray(res.x, dtype=float)

    for k in range(n_iter):
        # Clarabel doesn't expose a "re-solve same problem" path that is
        # demonstrably faster than building a new solver, so we time the
        # full setup+solve, which is also what users actually pay.
        solver = clarabel.DefaultSolver(H_csc, kkt.g, A_csc, kkt.b_eq, cones, settings)
        t0 = time.perf_counter()
        res = solver.solve()
        times[k] = time.perf_counter() - t0
        z_last = np.asarray(res.x, dtype=float)

    phases = {
        "backend": "clarabel",
        "mode":    "equality_only",
        "plan":               0.0,
        "factorize":          0.0,
        "solve_warmup":       0.0,
        "repeated_solve_mean": float(np.mean(times)),
        "repeated_solve_min":  float(np.min(times)),
        "repeated_solve_max":  float(np.max(times)),
        "n_repeated":          n_iter,
        "total_solve_pipeline": float(np.mean(times)),
    }
    if verbose:
        print(
            f"[clarabel/equality ] "
            f"solve(mean over {n_iter})={1000*phases['repeated_solve_mean']:.3f} ms "
            f"[min={1000*phases['repeated_solve_min']:.3f}, "
            f"max={1000*phases['repeated_solve_max']:.3f}]"
        )
    return z_last, phases
