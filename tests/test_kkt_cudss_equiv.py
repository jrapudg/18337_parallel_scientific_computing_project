"""
Equivalence test: cuDSS KKT solve vs Riccati (NumPy LQT reference).

This test is skipped automatically if CUDA/cuDSS Python deps are unavailable
(`cupy`, `nvmath`) or no CUDA device is visible.
"""

from __future__ import annotations

import unittest

import numpy as np

import parallel_control.lqt_np as lqt_np


def _have_cudss_stack() -> tuple[bool, str]:
    try:
        import cupy as cp  # noqa: F401
        import nvmath  # noqa: F401
        import nvmath.bindings.cudss as cudss  # noqa: F401
    except Exception as exc:  # pragma: no cover
        return False, f"cuDSS stack not importable: {exc}"
    try:
        import cupy as cp

        ndev = int(cp.cuda.runtime.getDeviceCount())
        if ndev <= 0:
            return False, "no CUDA device found"
    except Exception as exc:  # pragma: no cover
        return False, f"CUDA runtime error: {exc}"
    return True, ""


def _make_random_lqt(T: int = 8, seed: int = 123) -> tuple[lqt_np.LQT, np.ndarray]:
    """Random LQT, same structure as :mod:`tests.test_lqt_tf`."""
    rng = np.random.default_rng(seed)
    nx = 6
    nu = 3
    nr = 4

    x0 = rng.standard_normal(nx)

    c = []
    F = []
    r = []
    H = []
    L = []
    X = []
    U = []

    HT = rng.standard_normal((nr, nx))
    rT = rng.standard_normal(nr)
    XT = rng.standard_normal((nr, 2 * nr))
    XT = XT @ XT.T + 1e-3 * np.eye(nr)

    for _ in range(T):
        c.append(rng.standard_normal(nx))
        F.append(rng.standard_normal((nx, nx)))
        r.append(rng.standard_normal(nr))
        H.append(rng.standard_normal((nr, nx)))
        L.append(rng.standard_normal((nx, nu)))
        Xi = rng.standard_normal((nr, 2 * nr))
        X.append(Xi @ Xi.T + 1e-3 * np.eye(nr))
        Ui = rng.standard_normal((nu, 2 * nu))
        U.append(Ui @ Ui.T + np.eye(nu))

    lqt = lqt_np.LQT.checkAndExpand(F, L, X, U, XT, c, H, r, HT, rT, None, None, None, T)
    return lqt, x0


_OK, _SKIP_REASON = _have_cudss_stack()


@unittest.skipUnless(_OK, _SKIP_REASON)
class KktCudssEquivTest(unittest.TestCase):
    def test_cudss_kkt_matches_riccati_u_x(self) -> None:
        from parallel_control.kkt_cudss_solve import make_qp_from_lqt, solve_kkt_cudss

        # Small-ish T keeps test runtime reasonable while exercising GPU path.
        lqt, x0 = _make_random_lqt(T=12, seed=7)

        # Riccati reference (NumPy implementation).
        Kx_list, d_list, _, _ = lqt.seqBackwardPass()
        u_ref_list, x_ref_list = lqt.seqForwardPass(x0, Kx_list, d_list)
        u_ref = np.stack(u_ref_list, axis=0)  # [T, nu]
        x_ref = np.stack(x_ref_list[1:], axis=0)  # drop x0 → [T, nx]

        # KKT solve on GPU.
        H_kkt, g_kkt, dims = make_qp_from_lqt(lqt, x0)
        z, _times, _backend = solve_kkt_cudss(H_kkt, g_kkt, n_iter=3, verbose=False)

        T = int(dims["T"])
        n = int(dims["n"])
        m = int(dims["m"])
        nx = int(dims["nx"])
        nu = int(dims["nu"])

        self.assertEqual(u_ref.shape, (T, m))
        self.assertEqual(x_ref.shape, (T, n))

        # Variable layout in make_qp_from_lqt:
        # z = [x1..xT, u0..u_{T-1}, lambdas], where x-block length is nx=T*n and u-block length is nu=T*m.
        x_kkt = z[:nx].reshape(T, n)
        u_kkt = z[nx : nx + nu].reshape(T, m)

        # cuDSS solves in float64; allow small numerical error.
        np.testing.assert_allclose(u_kkt, u_ref, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(x_kkt, x_ref, rtol=1e-6, atol=1e-7)

