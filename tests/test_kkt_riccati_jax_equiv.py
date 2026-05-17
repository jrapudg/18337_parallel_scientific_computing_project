"""
Equivalence tests: JAX Riccati path (:mod:`parallel_control.riccati_jax` + LQT conversion)
vs TensorFlow LQT (:mod:`parallel_control.lqt_tf`).

Uses the same random LQT construction as :mod:`tests.test_lqt_tf`.

Tolerances are slightly looser than TF-vs-NumPy in :mod:`tests.test_lqt_tf` because JAX uses
``scipy.linalg.solve`` / different numerics while TensorFlow LQT uses Cholesky-based solves.
"""

from __future__ import annotations

import unittest

import numpy as np

import parallel_control.lqt_np as lqt_np

_SKIP: str | None = None
tf = None  # type: ignore
lqt_tf = None  # type: ignore
jax = None  # type: ignore
lqt_parallel_bw = lqt_parallel_fw = None  # type: ignore
as_jnp = lqt_to_tvlqr_riccati_args = None  # type: ignore
rollout = rollout_gpu = tvlqr = tvlqr_gpu = None  # type: ignore

try:
    import tensorflow as tf

    import parallel_control.lqt_tf as lqt_tf
    from parallel_control.linear_speedtest import lqt_parallel_bw, lqt_parallel_fw

    import jax

    from parallel_control.kkt_riccati_solve import as_jnp, lqt_to_tvlqr_riccati_args
    from parallel_control.riccati_jax import rollout, rollout_gpu, tvlqr, tvlqr_gpu
except Exception as exc:  # pragma: no cover - import-time env issues (e.g. missing tf_keras)
    _SKIP = f"JAX/TensorFlow LQT stack not importable: {exc}"


def _have_deps() -> bool:
    return _SKIP is None


def _make_random_lqt(T: int = 5, seed: int = 123):
    """Same layout as :meth:`tests.test_lqt_tf.LQT_tf_UnitTest.setupRndLQT`."""
    rng = np.random.default_rng(seed)
    nx = 4
    nu = 2
    nr = 3
    x0 = rng.standard_normal(nx)
    c = T * [0]
    F = T * [0]
    r = T * [0]
    H = T * [0]
    L = T * [0]
    X = T * [0]
    U = T * [0]
    HT = rng.standard_normal((nr, nx))
    rT = rng.standard_normal(nr)
    XT = rng.standard_normal((nr, 2 * nr))
    XT = XT @ XT.T
    for i in range(T):
        c[i] = rng.standard_normal(nx)
        F[i] = rng.standard_normal((nx, nx))
        r[i] = rng.standard_normal(nr)
        H[i] = rng.standard_normal((nr, nx))
        L[i] = rng.standard_normal((nx, nu))
        X[i] = rng.standard_normal((nr, 2 * nr))
        X[i] = X[i] @ X[i].T
        U[i] = rng.standard_normal((nu, 2 * nu))
        U[i] = U[i] @ U[i].T + np.eye(nu)
    lqt = lqt_np.LQT.checkAndExpand(F, L, X, U, XT, c, H, r, HT, rT, None, None, None, T)
    return lqt, x0


@unittest.skipUnless(_have_deps(), _SKIP or "missing dependencies")
class RiccatiJaxTfEquivTest(unittest.TestCase):
    """JAX TV-LQR + rollout vs TensorFlow LQT sequential / parallel passes."""

    rtol: float = 1e-4
    atol: float = 1e-5

    def _tf_tensors(self, lqt, x0, dtype=tf.float64):
        Fs, cs, Ls, Hs, HT, rs, rT, Xs, XT, Us = lqt_tf.lqt_np_to_tf(lqt, dtype=dtype)
        x0_tf = tf.convert_to_tensor(x0, dtype=dtype)
        return x0_tf, Fs, cs, Ls, Hs, HT, rs, rT, Xs, XT, Us

    def test_sequential_trajectory_matches_lqt_tf(self):
        lqt, x0 = _make_random_lqt(T=5, seed=123)
        x0_tf, Fs, cs, Ls, Hs, HT, rs, rT, Xs, XT, Us = self._tf_tensors(lqt, x0)

        Ss, vs, Kxs, ds = lqt_tf.lqt_seq_backwardpass(
            Fs, cs, Ls, Hs, HT, rs, rT, Xs, XT, Us
        )
        xs_tf, us_tf = lqt_tf.lqt_seq_forwardpass(x0_tf, Fs, cs, Ls, Kxs, ds)

        Q, q, R, r_u, M, A, B, c = lqt_to_tvlqr_riccati_args(
            Fs, cs, Ls, Hs, HT, rs, rT, Xs, XT, Us
        )
        K, k, _, _ = tvlqr(Q, q, R, r_u, M, A, B, c)
        x0_j = as_jnp(x0_tf)
        xs_j, us_j = rollout(K, k, x0_j, A, B, c)
        xs_j = np.asarray(jax.device_get(xs_j))
        us_j = np.asarray(jax.device_get(us_j))

        xs_tf_np = xs_tf.numpy()
        us_tf_np = us_tf.numpy()

        np.testing.assert_allclose(xs_j, xs_tf_np, rtol=self.rtol, atol=self.atol)
        np.testing.assert_allclose(us_j, us_tf_np, rtol=self.rtol, atol=self.atol)

    def test_parallel_tf_matches_sequential_reference(self):
        """Sanity: TF parallel pass matches sequential (same as :mod:`test_lqt_tf`)."""
        lqt, x0 = _make_random_lqt(T=5, seed=456)
        x0_tf, Fs, cs, Ls, Hs, HT, rs, rT, Xs, XT, Us = self._tf_tensors(lqt, x0)

        Ss_s, vs_s, Kxs_s, ds_s = lqt_tf.lqt_seq_backwardpass(
            Fs, cs, Ls, Hs, HT, rs, rT, Xs, XT, Us
        )
        xs_s, us_s = lqt_tf.lqt_seq_forwardpass(x0_tf, Fs, cs, Ls, Kxs_s, ds_s)

        Ss_p, vs_p, Kxs_p, ds_p = lqt_parallel_bw(
            Fs, cs, Ls, Hs, HT, rs, rT, Xs, XT, Us
        )
        xs_p, us_p = lqt_parallel_fw(
            x0_tf, Fs, cs, Ls, Hs, rs, Xs, Us, Ss_p, vs_p, Kxs_p, ds_p
        )

        np.testing.assert_allclose(xs_p.numpy(), xs_s.numpy(), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(us_p.numpy(), us_s.numpy(), rtol=1e-9, atol=1e-9)

    def test_parallel_jax_matches_tf_parallel(self):
        lqt, x0 = _make_random_lqt(T=5, seed=789)
        x0_tf, Fs, cs, Ls, Hs, HT, rs, rT, Xs, XT, Us = self._tf_tensors(lqt, x0)

        Ss, vs, Kxs, ds = lqt_parallel_bw(
            Fs, cs, Ls, Hs, HT, rs, rT, Xs, XT, Us
        )
        xs_tf, us_tf = lqt_parallel_fw(
            x0_tf, Fs, cs, Ls, Hs, rs, Xs, Us, Ss, vs, Kxs, ds
        )

        Q, q, R, r_u, M, A, B, c = lqt_to_tvlqr_riccati_args(
            Fs, cs, Ls, Hs, HT, rs, rT, Xs, XT, Us
        )
        K, k, _, _ = tvlqr_gpu(Q, q, R, r_u, M, A, B, c)
        x0_j = as_jnp(x0_tf)
        xs_j, us_j = rollout_gpu(K, k, x0_j, A, B, c)
        xs_j = np.asarray(jax.device_get(xs_j))
        us_j = np.asarray(jax.device_get(us_j))

        np.testing.assert_allclose(xs_j, xs_tf.numpy(), rtol=self.rtol, atol=self.atol)
        np.testing.assert_allclose(us_j, us_tf.numpy(), rtol=self.rtol, atol=self.atol)

    def test_gain_sign_convention_k_equals_neg_kx(self):
        """LQT uses ``u = -Kx @ x + d``; JAX uses ``u = K @ x + k`` → ``K ≈ -Kx``, ``k ≈ d``."""
        lqt, x0 = _make_random_lqt(T=5, seed=321)
        x0_tf, Fs, cs, Ls, Hs, HT, rs, rT, Xs, XT, Us = self._tf_tensors(lqt, x0)

        _, _, Kxs, ds = lqt_tf.lqt_seq_backwardpass(
            Fs, cs, Ls, Hs, HT, rs, rT, Xs, XT, Us
        )
        Q, q, R, r_u, M, A, B, c = lqt_to_tvlqr_riccati_args(
            Fs, cs, Ls, Hs, HT, rs, rT, Xs, XT, Us
        )
        K, k, _, _ = tvlqr(Q, q, R, r_u, M, A, B, c)

        Kxs_np = Kxs.numpy()
        ds_np = ds.numpy()
        K_np = np.asarray(jax.device_get(K))
        k_np = np.asarray(jax.device_get(k))

        np.testing.assert_allclose(K_np, -Kxs_np, rtol=self.rtol, atol=self.atol)
        np.testing.assert_allclose(k_np, ds_np, rtol=self.rtol, atol=self.atol)


if __name__ == "__main__":
    unittest.main()
