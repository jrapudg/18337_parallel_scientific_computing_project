"""
benchmark_console_horizon_constrained.py

Sweeps horizon N at fixed (nx, nu) for the equality-constrained TV-LQR problem:
    min  sum_t  0.5 x_t' Q x_t + 0.5 u_t' R u_t
    s.t. x_{t+1} = A x_t + B u_t
         D_t u_t = 0          (nc=1 equality constraint per step)

Solvers compared:
  - Riccati-Seq-{CPU,GPU}   : tvlqr_constrained      (O(T) lax.scan)
  - Riccati-Par-{CPU,GPU}   : tvlqr_gpu_constrained  (O(log T) assoc. scan)
  - CuDSS-{general,symmetric,spd_schur}
  - Clarabel

Output format (CSV lines between sentinel tags):
    N,nx_nu,algo,ms
"""

import os
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_compilation_cache_dir", "./jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

from python.random_linear_system import create_random_linear_system
from python.riccati_constrained_jax import (
    tvlqr_constrained,
    tvlqr_gpu_constrained,
    make_dummy_constraints,
    build_constrained_kkt,
    solve_constrained_qp_cudss,
    solve_constrained_qp_clarabel,
)


def _build_arrays(prob, nc: int = 1, seed: int = 0):
    """Expand time-invariant LinearSystemProblem to time-varying JAX arrays."""
    nx, nu, N = prob.A.shape[0], prob.B.shape[1], prob.N

    Q_np  = np.stack([prob.Q]  * (N + 1))
    q_np  = np.zeros((N + 1, nx))
    R_np  = np.stack([prob.R]  * N)
    r_np  = np.zeros((N, nu))
    F_np  = np.zeros((N, nx, nu))
    A_np  = np.stack([prob.A]  * N)
    B_np  = np.stack([prob.B]  * N)
    b_np  = np.zeros((N, nx))

    C_np, D_np, d_np = make_dummy_constraints(N, nx, nu, nc=nc, seed=seed)
    return (Q_np, q_np, R_np, r_np, F_np, A_np, B_np, b_np, C_np, D_np, d_np)


def _time_jax(fn, args, n_iter: int):
    jax.block_until_ready(fn(*args))
    t0 = time.perf_counter()
    for _ in range(n_iter):
        jax.block_until_ready(fn(*args))
    return (time.perf_counter() - t0) / n_iter * 1e3


def run_benchmark():
    N_list = [40, 80, 200, 500, 800, 2000, 10000, 40000]
    dims   = [(4, 2), (12, 4)]
    nc     = 1
    n_iter = 10

    cpu_dev = jax.devices("cpu")[0]
    gpu_dev = jax.devices("gpu")[0] if jax.devices("gpu") else None

    print("\n---BENCHMARK_HORIZON_CONSTRAINED_START---")
    print("N,nx_nu,algo,ms")
    sys.stdout.flush()

    for N in N_list:
        for nx, nu in dims:
            try:
                prob = create_random_linear_system(nx=nx, nu=nu, N=N)
            except Exception:
                continue

            arrs      = _build_arrays(prob, nc=nc)
            to_j      = lambda x: jnp.array(x)
            j_args    = tuple(map(to_j, arrs))
            total_dim = nx + nu

            # ---- Clarabel (CPU) ----------------------------------------
            try:
                Q_np, q_np, R_np, r_np, _, A_np, B_np, b_np, C_np, D_np, d_np = arrs
                kkt = build_constrained_kkt(
                    Q_np, q_np, R_np, r_np, A_np, B_np, b_np, prob.x0,
                    C_np, D_np, d_np,
                )
                _, times_cl = solve_constrained_qp_clarabel(kkt, n_iter=n_iter)
                print(f"{N},{total_dim},Clarabel,{np.mean(times_cl)*1000:.6f}")
            except Exception:
                pass

            # ---- JAX Riccati: CPU --------------------------------------
            with jax.default_device(cpu_dev):
                try:
                    ms = _time_jax(tvlqr_constrained, j_args, n_iter)
                    print(f"{N},{total_dim},Riccati-Seq-CPU,{ms:.6f}")
                except Exception:
                    pass
                try:
                    ms = _time_jax(tvlqr_gpu_constrained, j_args, n_iter)
                    print(f"{N},{total_dim},Riccati-Par-CPU,{ms:.6f}")
                except Exception:
                    pass

            # ---- JAX Riccati + CuDSS: GPU ------------------------------
            if gpu_dev:
                with jax.default_device(gpu_dev):
                    try:
                        ms = _time_jax(tvlqr_constrained, j_args, n_iter)
                        print(f"{N},{total_dim},Riccati-Seq-GPU,{ms:.6f}")
                    except Exception:
                        pass
                    try:
                        ms = _time_jax(tvlqr_gpu_constrained, j_args, n_iter)
                        print(f"{N},{total_dim},Riccati-Par-GPU,{ms:.6f}")
                    except Exception:
                        pass

                    for mode in ("general", "symmetric", "spd_schur"):
                        try:
                            Q_np, q_np, R_np, r_np, _, A_np, B_np, b_np, C_np, D_np, d_np = arrs
                            kkt = build_constrained_kkt(
                                Q_np, q_np, R_np, r_np, A_np, B_np, b_np, prob.x0,
                                C_np, D_np, d_np,
                            )
                            _, _, phases = solve_constrained_qp_cudss(
                                kkt, mode=mode, n_iter=n_iter, verbose=False)
                            val = (phases["repeated_solve_mean"] + phases["factorize"]) * 1000
                            print(f"{N},{total_dim},CuDSS-{mode},{val:.6f}")
                        except Exception:
                            pass

            sys.stdout.flush()

    print("---BENCHMARK_HORIZON_CONSTRAINED_END---")


if __name__ == "__main__":
    run_benchmark()
