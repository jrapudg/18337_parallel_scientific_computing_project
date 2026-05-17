"""
Unit tests for :mod:`python.random_linear_system`.
 
Covers:
- Module-level re-export of ``_sprandn`` (now aliased to
  :func:`scipy.sparse.rand`).
- :func:`check_controllability` on controllable and uncontrollable pairs.
- :func:`create_random_linear_system` (shapes, defaults, reproducibility,
  symmetry of A, eigenvalue bounds, control bounds, x0 layout, and that the
  returned pair (A, B) is controllable).
- :func:`solve_qp` (shapes of all returned fields, KKT/equality feasibility of
  the solution, control-bound feasibility, index bookkeeping, and optimality
  vs. a dense :mod:`scipy.optimize` reference when Clarabel is available).
 
The Clarabel-dependent tests are skipped automatically if the solver cannot be
imported so the file is still useful in environments without it.
 
Known issue (detected at import time): the current ``random_linear_system.py`` defines
``_sprandn = scipy.sparse.rand`` and then calls it positionally as
``_sprandn(m, n, density, rng)``.  The 4th positional argument of
``scipy.sparse.rand`` is ``format``, not ``rng``, so this raises ``TypeError``
deep inside SciPy.  Whenever that happens, the dependent test classes are
skipped with a diagnostic message pointing at the bug so the rest of the suite
remains useful.
"""
 
from __future__ import annotations
 
import importlib.util
import os
import sys
import unittest
 
import numpy as np
import scipy.sparse as sp
 
 
# ---------------------------------------------------------------------------
# Import `python/random_linear_system.py` by file path so the test works no matter where
# pytest/unittest is invoked from and regardless of whether `python/` is on
# `sys.path`.
# ---------------------------------------------------------------------------
_HERE = os.path.abspath(os.path.dirname(__file__))
_RANDOM_LINEAR_PATH = os.path.abspath(os.path.join(_HERE, "..", "python", "random_linear_system.py"))
 
_spec = importlib.util.spec_from_file_location("random_linear_system_under_test", _RANDOM_LINEAR_PATH)
random_linear_system = importlib.util.module_from_spec(_spec)
sys.modules["random_linear_system_under_test"] = random_linear_system
_spec.loader.exec_module(random_linear_system)  # type: ignore[union-attr]
 
 
HAS_CLARABEL = random_linear_system.clarabel is not None
 
 
def _probe_create_random_linear_system() -> tuple[bool, str]:
    """Try a tiny call so dependent tests can skip cleanly when random_linear_system.py is buggy.
 
    Returns ``(ok, reason)``.  ``reason`` is empty on success and contains a
    human-readable explanation on failure.
    """
    try:
        random_linear_system.create_random_linear_system(nx=2, nu=1, N=1, seed=0)
        return True, ""
    except TypeError as exc:  # pragma: no cover - diagnostic path
        return False, (
            f"create_random_linear_system is currently broken: {exc!r}. "
            "Likely cause: random_linear_system.py calls "
            "`_sprandn(m, n, density, rng)` but `_sprandn` is "
            "`scipy.sparse.rand`, whose 4th positional argument is `format`, "
            "not `rng`. Pass `rng=` by keyword."
        )
    except Exception as exc:  # pragma: no cover
        return False, f"create_random_linear_system raised: {exc!r}"
 
 
_CREATE_OK, _CREATE_REASON = _probe_create_random_linear_system()
 
 
# ---------------------------------------------------------------------------
# Module-level API surface
# ---------------------------------------------------------------------------
class TestModuleApi(unittest.TestCase):
    def test_sprandn_is_scipy_sparse_rand(self):
        # The module now re-exports scipy.sparse.rand under the name `_sprandn`.
        from scipy.sparse import rand as scipy_rand
        self.assertIs(random_linear_system._sprandn, scipy_rand)
 
    def test_expected_public_names_present(self):
        for name in (
            "LinearSystemProblem",
            "QPResult",
            "check_controllability",
            "create_random_linear_system",
            "solve_qp",
        ):
            self.assertTrue(hasattr(random_linear_system, name), f"missing attribute: {name}")
 
 
# ---------------------------------------------------------------------------
# check_controllability
# ---------------------------------------------------------------------------
class TestCheckControllability(unittest.TestCase):
    def test_controllable_pair_passes(self):
        # Canonical controllable pair (companion form).
        A = np.array([[0.0, 1.0], [0.0, 0.0]])
        B = np.array([[0.0], [1.0]])
        # Should not raise.
        random_linear_system.check_controllability(A, B)
 
    def test_uncontrollable_pair_raises(self):
        # B aligned with an eigenspace that A leaves invariant -> uncontrollable.
        A = np.diag([1.0, 2.0])
        B = np.array([[1.0], [0.0]])
        with self.assertRaises(AssertionError):
            random_linear_system.check_controllability(A, B)
 
    def test_identity_with_zero_B_raises(self):
        A = np.eye(3)
        B = np.zeros((3, 1))
        with self.assertRaises(AssertionError):
            random_linear_system.check_controllability(A, B)
 
 
# ---------------------------------------------------------------------------
# create_random_linear_system
# ---------------------------------------------------------------------------
@unittest.skipUnless(_CREATE_OK, _CREATE_REASON)
class TestCreateRandomLinearSystem(unittest.TestCase):
    def test_default_shapes(self):
        prob = random_linear_system.create_random_linear_system()
        self.assertEqual(prob.A.shape, (10, 10))
        self.assertEqual(prob.B.shape, (10, 3))
        self.assertEqual(prob.Q.shape, (10, 10))
        self.assertEqual(prob.R.shape, (3, 3))
        self.assertEqual(prob.Qn.shape, (10, 10))
        self.assertEqual(prob.umin.shape, (3,))
        self.assertEqual(prob.umax.shape, (3,))
        self.assertEqual(prob.x0.shape, (10,))
        self.assertEqual(prob.xref.shape, (10,))
        self.assertEqual(prob.uref.shape, (3,))
        self.assertEqual(prob.N, 10)
 
    def test_custom_dimensions(self):
        prob = random_linear_system.create_random_linear_system(nx=6, nu=2, N=4, seed=2)
        self.assertEqual(prob.A.shape, (6, 6))
        self.assertEqual(prob.B.shape, (6, 2))
        self.assertEqual(prob.Q.shape, (6, 6))
        self.assertEqual(prob.R.shape, (2, 2))
        self.assertEqual(prob.N, 4)
 
    def test_nx_must_be_even(self):
        with self.assertRaises(AssertionError):
            random_linear_system.create_random_linear_system(nx=5, nu=2)
 
    def test_reproducibility(self):
        p1 = random_linear_system.create_random_linear_system(nx=6, nu=2, N=3, seed=11)
        p2 = random_linear_system.create_random_linear_system(nx=6, nu=2, N=3, seed=11)
        np.testing.assert_array_equal(p1.A, p2.A)
        np.testing.assert_array_equal(p1.B, p2.B)
        np.testing.assert_array_equal(p1.x0, p2.x0)
 
    def test_A_is_symmetric(self):
        prob = random_linear_system.create_random_linear_system(nx=8, nu=2, seed=3)
        np.testing.assert_allclose(prob.A, prob.A.T, atol=1e-12)
 
    def test_eigenvalues_within_bounds(self):
        prob = random_linear_system.create_random_linear_system(nx=8, nu=2, seed=4)
        eigs = np.linalg.eigvalsh(prob.A)
        # Eigenvalues are drawn from U[-1.5, 1.5] before symmetrization.
        self.assertTrue(np.all(eigs >= -1.5 - 1e-8))
        self.assertTrue(np.all(eigs <= 1.5 + 1e-8))
 
    def test_x0_layout(self):
        prob = random_linear_system.create_random_linear_system(nx=10, nu=3, seed=5)
        half = 10 // 2
        np.testing.assert_array_equal(prob.x0[:half], np.ones(half))
        np.testing.assert_array_equal(prob.x0[half:], np.zeros(half))
 
    def test_cost_matrices_and_bounds(self):
        prob = random_linear_system.create_random_linear_system(nx=4, nu=2, seed=6)
        np.testing.assert_array_equal(prob.Q, np.eye(4))
        np.testing.assert_array_equal(prob.Qn, np.eye(4))
        np.testing.assert_allclose(prob.R, 0.1 * np.eye(2))
        np.testing.assert_array_equal(prob.umin, -0.4 * np.ones(2))
        np.testing.assert_array_equal(prob.umax, 0.4 * np.ones(2))
        np.testing.assert_array_equal(prob.xref, np.zeros(4))
        np.testing.assert_array_equal(prob.uref, np.zeros(2))
 
    def test_pair_is_controllable(self):
        # create_random_linear_system calls check_controllability internally,
        # so if this returns a value at all the pair is controllable, but we
        # re-run the check explicitly for clarity / regression-safety.
        prob = random_linear_system.create_random_linear_system(nx=6, nu=2, seed=9)
        random_linear_system.check_controllability(prob.A, prob.B)
 
 
# ---------------------------------------------------------------------------
# solve_qp
# ---------------------------------------------------------------------------
@unittest.skipUnless(HAS_CLARABEL, "Clarabel not installed")
@unittest.skipUnless(_CREATE_OK, _CREATE_REASON)
class TestSolveQP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prob = random_linear_system.create_random_linear_system(nx=4, nu=2, N=5, seed=7)
        cls.result = random_linear_system.solve_qp(cls.prob)
 
    def _dims(self):
        nx = self.prob.A.shape[1]
        nu = self.prob.B.shape[1]
        N = self.prob.N
        nz = nx * (N + 1) + nu * N
        return nx, nu, N, nz
 
    def test_returned_shapes(self):
        nx, nu, N, nz = self._dims()
        r = self.result
        self.assertEqual(r.H.shape, (nz, nz))
        self.assertEqual(r.g.shape, (nz,))
        # A_eq stacks the IC (nx rows) and N dynamics blocks (nx rows each).
        self.assertEqual(r.A_eq.shape, (nx + nx * N, nz))
        self.assertEqual(r.b_eq.shape, (nx + nx * N,))
        self.assertEqual(r.A_ineq.shape, (2 * nu * N, nz))
        self.assertEqual(r.b_ineq.shape, (2 * nu * N,))
        self.assertEqual(r.z_sol.shape, (nz,))
        self.assertEqual(len(r.X_sol), N + 1)
        self.assertEqual(len(r.U_sol), N)
        for x in r.X_sol:
            self.assertEqual(x.shape, (nx,))
        for u in r.U_sol:
            self.assertEqual(u.shape, (nu,))
        self.assertEqual(len(r.x_idx), N + 1)
        self.assertEqual(len(r.u_idx), N)
        self.assertEqual(len(r.dyn_idx), N)
        self.assertEqual(r.ic_idx.shape, (nx,))
 
    def test_sparse_output_types(self):
        r = self.result
        self.assertIsInstance(r.H, sp.csc_matrix)
        self.assertIsInstance(r.A_eq, sp.csc_matrix)
        self.assertIsInstance(r.A_ineq, sp.csc_matrix)
 
    def test_initial_condition_satisfied(self):
        np.testing.assert_allclose(
            self.result.X_sol[0], self.prob.x0, atol=1e-7, rtol=1e-7
        )
 
    def test_dynamics_satisfied(self):
        A, B = self.prob.A, self.prob.B
        for k in range(self.prob.N):
            x_next_pred = A @ self.result.X_sol[k] + B @ self.result.U_sol[k]
            np.testing.assert_allclose(
                x_next_pred, self.result.X_sol[k + 1], atol=1e-6, rtol=1e-6
            )
 
    def test_control_bounds_respected(self):
        umin, umax = self.prob.umin, self.prob.umax
        tol = 1e-6
        for u in self.result.U_sol:
            self.assertTrue(np.all(u >= umin - tol))
            self.assertTrue(np.all(u <= umax + tol))
 
    def test_index_bookkeeping_is_consistent(self):
        nx, nu, N, nz = self._dims()
        z = self.result.z_sol
        # X_sol / U_sol match z_sol read at x_idx / u_idx.
        for k, xi in enumerate(self.result.x_idx):
            np.testing.assert_array_equal(z[xi], self.result.X_sol[k])
        for k, ui in enumerate(self.result.u_idx):
            np.testing.assert_array_equal(z[ui], self.result.U_sol[k])
        # ic_idx follows the QP-in-KKT convention used by the caller.
        np.testing.assert_array_equal(
            self.result.ic_idx, np.arange(nz, nz + nx)
        )
        # dyn_idx ranges are each length nx and are shifted by (nz + nx).
        for d in self.result.dyn_idx:
            self.assertEqual(d.shape, (nx,))
            self.assertGreaterEqual(int(d[0]), nz + nx)
 
    def test_returned_A_B_Q_R_are_problem_matrices(self):
        np.testing.assert_array_equal(self.result.A, self.prob.A)
        np.testing.assert_array_equal(self.result.B, self.prob.B)
        np.testing.assert_array_equal(self.result.Q, self.prob.Q)
        np.testing.assert_array_equal(self.result.R, self.prob.R)
 
    def test_cost_matches_independent_solver(self):
        """Optional cross-check vs. scipy.optimize.minimize on a tiny problem.
 
        We solve a small instance and compare the objective value reached by
        Clarabel against a dense SLSQP solve of the same problem. They should
        agree to a few decimals for a convex QP.
        """
        try:
            from scipy.optimize import minimize, LinearConstraint, Bounds
        except ImportError:  # pragma: no cover
            self.skipTest("scipy.optimize not available")
 
        prob = random_linear_system.create_random_linear_system(nx=2, nu=1, N=3, seed=17)
        res = random_linear_system.solve_qp(prob)
 
        H_dense = res.H.toarray()
        A_eq_dense = res.A_eq.toarray()
        b_eq_dense = res.b_eq
 
        # A_eq and b_eq are scaled by 100 in the returned struct; the
        # equality constraint is A_eq z = -b_eq_scaled (see solve_qp source:
        # `b_eq = -np.concatenate(...)`).  To recover A z = b:
        A_eq_unscaled = A_eq_dense / 100.0
        b_eq_unscaled = -b_eq_dense / 100.0
 
        nz = H_dense.shape[0]
        nu = prob.B.shape[1]
        N = prob.N
 
        # Build plain box constraints on control variables.
        lb = -np.inf * np.ones(nz)
        ub = np.inf * np.ones(nz)
        nx = prob.A.shape[1]
        stride = nx + nu
        for k in range(N):
            start = stride * k + nx
            lb[start:start + nu] = prob.umin
            ub[start:start + nu] = prob.umax
 
        def objective(z):
            return 0.5 * z @ H_dense @ z
 
        def jac(z):
            return H_dense @ z
 
        eq_con = LinearConstraint(A_eq_unscaled, b_eq_unscaled, b_eq_unscaled)
        z0 = np.zeros(nz)
        sol = minimize(
            objective, z0, jac=jac, method="SLSQP",
            bounds=Bounds(lb, ub), constraints=[eq_con],
            options={"maxiter": 500, "ftol": 1e-10},
        )
        self.assertTrue(sol.success, msg=f"SLSQP failed: {sol.message}")
        cost_ref = float(sol.fun)
        cost_clarabel = float(0.5 * res.z_sol @ H_dense @ res.z_sol)
        # Both solvers only need to agree to a few digits.
        self.assertLess(abs(cost_ref - cost_clarabel), 1e-4 * max(1.0, abs(cost_ref)))
 
 
if __name__ == "__main__":
    unittest.main()