"""
python/riccati_jax.py
=====================

Self-contained JAX implementation of the unconstrained finite-horizon
time-varying LQR (Riccati) backward pass and forward roll-out, copied
from ``parallel_control.riccati_jax`` and trimmed to remove the
constrained variants and external helper imports.

We expose four jit-compiled primitives:

* ``tvlqr(Q, q, R, r, M, A, B, c)``       -- O(T) sequential backward pass
* ``tvlqr_gpu(Q, q, R, r, M, A, B, c)``   -- O(log T) parallel backward
                                             pass via ``lax.associative_scan``
                                             (Sarkka & Hassan, IEEE 9697418)
* ``rollout(K, k, x0, A, B, c)``          -- O(T) sequential forward roll-out
* ``rollout_gpu(K, k, x0, A, B, c)``      -- O(log T) parallel forward
                                             roll-out via ``lax.associative_scan``

Conventions (TV-LQR, matching MPX paper https://arxiv.org/pdf/2506.07823):

    Dynamics:  x_{k+1} = A_k x_k + B_k u_k + c_k        for k = 0..T-1
    Cost:      sum_{k=0}^{T-1} 1/2 x_k^T Q_k x_k + q_k^T x_k
                              + 1/2 u_k^T R_k u_k + r_k^T u_k
                              + u_k^T M_k^T x_k
                + 1/2 x_T^T Q_T x_T + q_T^T x_T

Shapes:
    Q : [T+1, n, n]        q : [T+1, n]
    R : [T,   m, m]        r : [T,   m]
    M : [T,   n, m]
    A : [T,   n, n]        B : [T,   n, m]   c : [T, n]
    x0: [n]

Returns from ``tvlqr`` / ``tvlqr_gpu``:
    K : [T, m, n]   k : [T, m]   P : [T+1, n, n]   p : [T+1, n]

Returns from ``rollout`` / ``rollout_gpu``:
    X : [T+1, n]   U : [T, m]
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import jit, lax, scipy, vmap


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _solve_spd(A, b):
    """Symmetric positive-definite solve via Cholesky."""
    L_low = scipy.linalg.cho_factor(A)
    return scipy.linalg.cho_solve(L_low, b)


# ---------------------------------------------------------------------------
# Single LQR step
# ---------------------------------------------------------------------------
def lqr_step(P, p, Q, q, R, r, M, A, B, c):
    """One backward Riccati step, returning ``(K, k, P_new, p_new)``."""
    symmetrize = lambda x: 0.5 * (x + x.T)

    AtP = A.T @ P
    AtPA = symmetrize(AtP @ A)
    BtP = B.T @ P
    BtPA = BtP @ A

    H = BtPA + M.T
    h = B.T @ p + BtP @ c + r

    G = symmetrize(R + BtP @ B)

    K_k = _solve_spd(G, -jnp.hstack((H, h.reshape([-1, 1]))))
    K = K_k[:, :-1]
    k = K_k[:, -1]

    P_new = symmetrize(Q + AtPA + K.T @ H)
    p_new = q + A.T @ p + AtP @ c + K.T @ h
    return K, k, P_new, p_new


# ---------------------------------------------------------------------------
# Sequential backward pass
# ---------------------------------------------------------------------------
@jit
def tvlqr(Q, q, R, r, M, A, B, c):
    """Sequential O(T) backward Riccati pass."""
    T = Q.shape[0] - 1
    n = Q.shape[1]

    def f(carry, t):
        P, p = carry
        K, k, P_new, p_new = lqr_step(
            P, p, Q[t], q[t], R[t], r[t], M[t], A[t], B[t], c[t]
        )
        return (P_new, p_new), (K, k, P_new, p_new)

    K, k, P, p = lax.scan(f, (Q[T], q[T]), jnp.arange(T), T, reverse=True)[1]
    return (
        K,
        k,
        jnp.concatenate([P, Q[T].reshape([1, n, n])]),
        jnp.concatenate([p, q[T].reshape([1, n])]),
    )


# ---------------------------------------------------------------------------
# Parallel backward pass (associative scan)
# ---------------------------------------------------------------------------
@jit
def tvlqr_gpu(Q, q, R, r, M, A, B, c):
    """O(log T) backward Riccati pass via associative scan."""
    T = Q.shape[0] - 1
    n = Q.shape[1]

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

        ArIClPr_inv = A_r @ jnp.linalg.inv(jnp.eye(n) + C_l @ P_r)
        AlTIPrCl_inv = A_l.T @ jnp.linalg.inv(jnp.eye(n) + P_r @ C_l)

        A_new = ArIClPr_inv @ A_l
        c_new = ArIClPr_inv @ (c_l - C_l @ p_r) + c_r
        C_new = ArIClPr_inv @ C_l @ A_r.T + C_r
        p_new = AlTIPrCl_inv @ (p_r + P_r @ c_l) + p_l
        P_new = AlTIPrCl_inv @ P_r @ A_l + P_l

        return jnp.concatenate(
            [
                A_new,
                c_new.reshape(1, n),
                C_new,
                p_new.reshape(1, n),
                P_new,
            ]
        )

    def chol_inv(t):
        L_low = scipy.linalg.cho_factor(R[t])
        m_ = R[t].shape[0]
        return scipy.linalg.cho_solve(L_low, jnp.eye(m_))

    Rinv = vmap(chol_inv)(jnp.arange(T))
    BRinv = vmap(lambda t: B[t] @ Rinv[t])(jnp.arange(T))
    MRinv = vmap(lambda t: M[t] @ Rinv[t])(jnp.arange(T))

    elems = jnp.concatenate(
        [
            jnp.concatenate(
                [
                    A - vmap(lambda t: BRinv[t] @ M[t].T)(jnp.arange(T)),
                    jnp.zeros([1, n, n]),
                ]
            ),
            jnp.concatenate(
                [
                    (c - vmap(lambda t: BRinv[t] @ r[t])(jnp.arange(T))).reshape(
                        [T, 1, n]
                    ),
                    jnp.zeros([1, 1, n]),
                ]
            ),
            jnp.concatenate(
                [
                    vmap(lambda t: BRinv[t] @ B[t].T)(jnp.arange(T)),
                    jnp.zeros([1, n, n]),
                ]
            ),
            q.reshape([T + 1, 1, n])
            - jnp.concatenate(
                [
                    vmap(lambda t: MRinv[t] @ r[t])(jnp.arange(T)).reshape(
                        [T, 1, n]
                    ),
                    jnp.zeros([1, 1, n]),
                ]
            ),
            Q
            - jnp.concatenate(
                [
                    vmap(lambda t: MRinv[t] @ M[t].T)(jnp.arange(T)),
                    jnp.zeros([1, n, n]),
                ]
            ),
        ],
        axis=1,
    )

    result = lax.associative_scan(lambda r_, l_: vmap(fn)(r_, l_), elems, reverse=True)
    
    P = result[:, -n:, :]
    p = result[:, 2 * n + 1, :]

    def getKs(t):
        BtP = B[t].T @ P[t + 1]
        BtPA = BtP @ A[t]

        H = BtPA + M[t].T
        h = B[t].T @ p[t + 1] + BtP @ c[t] + r[t]

        K_k = scipy.linalg.solve(
            R[t] + BtP @ B[t], -jnp.hstack((H, h.reshape([-1, 1])))
        )
        K = K_k[:, :-1]
        k = K_k[:, -1]
        return K, k

    K, k = vmap(getKs)(jnp.arange(T))
    return K, k, P, p


# ---------------------------------------------------------------------------
# Sequential forward roll-out
# ---------------------------------------------------------------------------
@jit
def rollout(K, k, x0, A, B, c):
    """Roll out u_t = K_t x_t + k_t with sequential scan."""
    T, n = c.shape

    def f(carry, t):
        x = carry
        u = K[t] @ x + k[t]
        next_x = A[t] @ x + B[t] @ u + c[t]
        return next_x, (next_x, u)

    X, U = lax.scan(f, x0, jnp.arange(T), T)[1]
    return jnp.concatenate([x0.reshape([1, n]), X]), U


# ---------------------------------------------------------------------------
# Parallel forward roll-out (associative scan)
# ---------------------------------------------------------------------------
@jit
def rollout_gpu(K, k, x0, A, B, c):
    """Roll out u_t = K_t x_t + k_t with O(log T) associative scan."""
    T, _, n = K.shape

    def fn(prev, next_):
        F = prev[:-1]
        f = prev[-1]
        G = next_[:-1]
        g = next_[-1]
        return jnp.concatenate([G @ F, (g + G @ f).reshape([1, n])])

    get_elem = lambda t: jnp.concatenate(
        [A[t] + B[t] @ K[t], (c[t] + B[t] @ k[t]).reshape([1, n])]
    )
    elems = vmap(get_elem)(jnp.arange(T))
    comp = lax.associative_scan(lambda l_, r_: vmap(fn)(l_, r_), elems)
    X = jnp.concatenate(
        [
            x0.reshape(1, n),
            vmap(lambda t: comp[t, :-1, :] @ x0 + comp[t, -1, :])(jnp.arange(T)),
        ]
    )
    U = vmap(lambda t: K[t] @ X[t] + k[t])(jnp.arange(T))
    return X, U
