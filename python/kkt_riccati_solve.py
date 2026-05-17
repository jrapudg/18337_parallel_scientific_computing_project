"""
python/kkt_riccati_solve.py
===========================

JAX Riccati solvers for the equality-only MPC QP coming from
``python.random_linear_system.create_random_linear_system``.

Counterpart of ``python/kkt_cudss_solve.py``: instead of factoring the
saddle-point KKT system with CuDSS, we solve the *same* finite-horizon
LQR problem with the structure-exploiting Riccati recursion.  Two
backward-pass strategies are exposed:

* ``lqt_sequential_riccati_solve_jax`` -- O(T) sequential scan
* ``lqt_parallel_riccati_solve_jax``   -- O(log T) parallel associative
                                          scan (Sarkka & Hassan)

Both wrappers compile their primitives, run an untimed warm-up, and then
report wall-clock means over ``n_iter`` repetitions of the
backward + forward pass.

Device placement is the **caller's** responsibility -- wrap the call in
``with jax.default_device(jax.devices('cpu')[0]): ...`` (or ``'gpu'``)
to pin both compilation and execution.

Inputs are produced by :func:`prepare_lqr_riccati_jax`, which converts a
:class:`python.random_linear_system.LinearSystemProblem` into the JAX
TV-LQR array layout consumed by ``riccati_jax.tvlqr`` /
``riccati_jax.tvlqr_gpu``.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

import jax
import jax.numpy as jnp

from python.random_linear_system import LinearSystemProblem
from python.riccati_jax import rollout, rollout_gpu, tvlqr, tvlqr_gpu


# ---------------------------------------------------------------------------
# Problem -> JAX array conversion
# ---------------------------------------------------------------------------
def prepare_lqr_riccati_jax(
    prob: LinearSystemProblem,
    dtype: Any = None,
) -> Tuple[jnp.ndarray, ...]:
    """Convert a ``LinearSystemProblem`` into JAX arrays for ``tvlqr`` /
    ``tvlqr_gpu``.

    The MPC problem is

        min   sum_{k=0}^{N-1} (1/2 x_k^T Q x_k + 1/2 u_k^T R u_k)
              + 1/2 x_N^T Q_n x_N
        s.t.  x_{k+1} = A x_k + B u_k,    x_0 = prob.x0

    which is a *time-invariant* LQR with no linear cost / cross / drift
    terms.  We tile the time-invariant blocks across ``T = N`` stages and
    pad the cost stack with the terminal cost.

    Returns the 9-tuple
    ``(x0, Q, q, R, r_u, M, A, B, c)`` of JAX arrays with shapes::

        x0  : [nx]
        Q   : [N+1, nx, nx]    q   : [N+1, nx]
        R   : [N,   nu, nu]    r_u : [N,   nu]
        M   : [N,   nx, nu]
        A   : [N,   nx, nx]    B   : [N,   nx, nu]    c : [N, nx]
    """
    dt = np.float64 if dtype is None else np.dtype(dtype)

    A_np = np.asarray(prob.A, dtype=dt)
    B_np = np.asarray(prob.B, dtype=dt)
    Q_np = np.asarray(prob.Q, dtype=dt)
    R_np = np.asarray(prob.R, dtype=dt)
    Qn_np = np.asarray(prob.Qn, dtype=dt)
    x0_np = np.asarray(prob.x0, dtype=dt).reshape(-1)

    nx = A_np.shape[0]
    nu = B_np.shape[1]
    N = int(prob.N)

    # Cost stacks.
    Q_stack = np.empty((N + 1, nx, nx), dtype=dt)
    Q_stack[:N] = Q_np
    Q_stack[N] = Qn_np
    q_stack = np.zeros((N + 1, nx), dtype=dt)

    R_stack = np.broadcast_to(R_np, (N, nu, nu)).copy()
    r_u_stack = np.zeros((N, nu), dtype=dt)
    M_stack = np.zeros((N, nx, nu), dtype=dt)

    # Dynamics stacks.
    A_stack = np.broadcast_to(A_np, (N, nx, nx)).copy()
    B_stack = np.broadcast_to(B_np, (N, nx, nu)).copy()
    c_stack = np.zeros((N, nx), dtype=dt)

    return (
        jnp.asarray(x0_np),
        jnp.asarray(Q_stack),
        jnp.asarray(q_stack),
        jnp.asarray(R_stack),
        jnp.asarray(r_u_stack),
        jnp.asarray(M_stack),
        jnp.asarray(A_stack),
        jnp.asarray(B_stack),
        jnp.asarray(c_stack),
    )


# ---------------------------------------------------------------------------
# Phase summary helper (kept local so this file is self-contained)
# ---------------------------------------------------------------------------
def _sum_phases_riccati(
    backward_sum_s: float,
    forward_sum_s: float,
    n_iter: int,
    extra_phases: Optional[Dict[str, float]],
) -> Dict[str, Any]:
    n = max(int(n_iter), 1)
    phases: Dict[str, Any] = {
        "backward_sum": float(backward_sum_s),
        "forward_sum": float(forward_sum_s),
        "backward_mean": float(backward_sum_s) / n,
        "forward_mean": float(forward_sum_s) / n,
        "n_iter": int(n_iter),
    }
    extra_sum = 0.0
    if extra_phases:
        for k, v in extra_phases.items():
            phases[k] = float(v)
            extra_sum += float(v)
    core = phases["backward_mean"] + phases["forward_mean"]
    phases["total_solve_pipeline"] = core + extra_sum
    return phases


# ---------------------------------------------------------------------------
# Sequential timing wrapper
# ---------------------------------------------------------------------------
def lqt_sequential_riccati_solve_jax(
    x0,
    Q,
    q,
    R,
    r_u,
    M,
    A,
    B,
    c,
    n_iter: int = 10,
    verbose: bool = True,
    return_phases: bool = False,
    extras: Optional[Dict[str, float]] = None,
):
    """Time the sequential O(T) Riccati backward + forward pass.

    Set the execution device in the caller, e.g.::

        with jax.default_device(jax.devices("cpu")[0]):
            ... = lqt_sequential_riccati_solve_jax(...)
    """
    # Warm-up (compile + dispatch).
    K, k, P, p = tvlqr(Q, q, R, r_u, M, A, B, c)
    xs, us = rollout(K, k, x0, A, B, c)
    K, k, P, p = jax.block_until_ready((K, k, P, p))
    xs, us = jax.block_until_ready((xs, us))

    bw_sum = fw_sum = 0.0
    for _ in range(n_iter):
        t = time.perf_counter()
        K, k, P, p = tvlqr(Q, q, R, r_u, M, A, B, c)
        K, k, P, p = jax.block_until_ready((K, k, P, p))
        bw_sum += time.perf_counter() - t

        t = time.perf_counter()
        xs, us = rollout(K, k, x0, A, B, c)
        xs, us = jax.block_until_ready((xs, us))
        fw_sum += time.perf_counter() - t

    mean_bwfw = (bw_sum + fw_sum) / max(n_iter, 1)
    phases = _sum_phases_riccati(bw_sum, fw_sum, n_iter, extras)
    phases["backend"] = "riccati seq jax"
    Tn = int(A.shape[0])
    D = int(A.shape[1])
    if verbose:
        print(
            "[riccati sequential solve jax] bw %.3f ms  fw %.3f ms  total %.3f ms"
            % (
                1000.0 * phases["backward_mean"],
                1000.0 * phases["forward_mean"],
                1000.0 * phases["total_solve_pipeline"],
            )
        )
    if return_phases:
        return Tn, D, mean_bwfw, phases, xs, us
    return Tn, D, mean_bwfw


# ---------------------------------------------------------------------------
# Parallel (associative-scan) timing wrapper
# ---------------------------------------------------------------------------
def lqt_parallel_riccati_solve_jax(
    x0,
    Q,
    q,
    R,
    r_u,
    M,
    A,
    B,
    c,
    n_iter: int = 10,
    verbose: bool = True,
    return_phases: bool = False,
    extras: Optional[Dict[str, float]] = None,
):
    """Time the O(log T) parallel Riccati backward + forward pass.

    Set the execution device in the caller, e.g.::

        with jax.default_device(jax.devices("gpu")[0]):
            ... = lqt_parallel_riccati_solve_jax(...)
    """
    K, k, P, p = tvlqr_gpu(Q, q, R, r_u, M, A, B, c)
    xs, us = rollout_gpu(K, k, x0, A, B, c)
    K, k, P, p = jax.block_until_ready((K, k, P, p))
    xs, us = jax.block_until_ready((xs, us))

    bw_sum = fw_sum = 0.0
    for _ in range(n_iter):
        t = time.perf_counter()
        K, k, P, p = tvlqr_gpu(Q, q, R, r_u, M, A, B, c)
        K, k, P, p = jax.block_until_ready((K, k, P, p))
        bw_sum += time.perf_counter() - t

        t = time.perf_counter()
        xs, us = rollout_gpu(K, k, x0, A, B, c)
        xs, us = jax.block_until_ready((xs, us))
        fw_sum += time.perf_counter() - t

    mean_bwfw = (bw_sum + fw_sum) / max(n_iter, 1)
    phases = _sum_phases_riccati(bw_sum, fw_sum, n_iter, extras)
    phases["backend"] = "riccati par jax"
    Tn = int(A.shape[0])
    D = int(A.shape[1])
    if verbose:
        print(
            "[riccati parallel solve jax] bw %.3f ms  fw %.3f ms  total %.3f ms"
            % (
                1000.0 * phases["backward_mean"],
                1000.0 * phases["forward_mean"],
                1000.0 * phases["total_solve_pipeline"],
            )
        )
    if return_phases:
        return Tn, D, mean_bwfw, phases, xs, us
    return Tn, D, mean_bwfw


# ---------------------------------------------------------------------------
# Convenience: solve a LinearSystemProblem end-to-end with a chosen mode
# ---------------------------------------------------------------------------
def solve_lqr_riccati(
    prob: LinearSystemProblem,
    *,
    mode: str = "sequential",
    n_iter: int = 10,
    verbose: bool = True,
    device: Optional[jax.Device] = None,
    dtype: Any = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """End-to-end Riccati solve for a ``LinearSystemProblem``.

    Returns ``(z, phases)`` where ``z`` is the same primal vector layout
    used by ``python/kkt_cudss_solve.py``: stages packed as
    ``[(x_k, u_k) for k=0..N-1] + [x_N]`` so it can be diffed against the
    CuDSS / Clarabel solutions.
    """
    if mode not in ("sequential", "parallel"):
        raise ValueError(f"mode must be 'sequential' or 'parallel', got {mode!r}")

    args = prepare_lqr_riccati_jax(prob, dtype=dtype)
    solver = (
        lqt_sequential_riccati_solve_jax
        if mode == "sequential"
        else lqt_parallel_riccati_solve_jax
    )

    ctx = jax.default_device(device) if device is not None else _NullCtx()
    with ctx:
        Tn, D, mean_bwfw, phases, xs, us = solver(
            *args, n_iter=n_iter, verbose=verbose, return_phases=True,
        )

    nx = int(prob.A.shape[0])
    nu = int(prob.B.shape[1])
    N = int(prob.N)
    xs_np = np.asarray(xs)
    us_np = np.asarray(us)
    z = np.empty(nx * (N + 1) + nu * N, dtype=np.float64)
    stride = nx + nu
    for k in range(N):
        z[k * stride : k * stride + nx] = xs_np[k]
        z[k * stride + nx : (k + 1) * stride] = us_np[k]
    z[N * stride : N * stride + nx] = xs_np[N]
    return z, phases


class _NullCtx:
    """Trivial context manager when no device override is requested."""

    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False
