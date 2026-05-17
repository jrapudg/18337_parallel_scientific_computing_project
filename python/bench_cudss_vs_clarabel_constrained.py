"""
python/bench_cudss_vs_clarabel_constrained.py
=============================================

Wall-clock benchmark comparing CuDSS against Clarabel on the
equality-constrained TV-LQR QP:

    min  sum_t  0.5 x_t' Q x_t + 0.5 u_t' R u_t
    s.t. x_{t+1} = A x_t + B u_t   (dynamics)
         D_t u_t = 0                 (nc equality constraints per step)

CuDSS formulations:
  * ``general``   -- full saddle-point KKT,  MatrixType.GENERAL  (LU)
  * ``symmetric`` -- full saddle-point KKT,  MatrixType.SYMMETRIC (LDL^T)
  * ``spd_schur`` -- Schur complement S = A H^{-1} A^T, MatrixType.SPD (Cholesky)

Run:
    python -m python.bench_cudss_vs_clarabel_constrained
    python -m python.bench_cudss_vs_clarabel_constrained --nx 12 --nu 4 --N 100 --nc 2
"""

from __future__ import annotations

import argparse
import sys
from typing import Dict, List, Tuple

import numpy as np

from python.random_linear_system import create_random_linear_system
from python.riccati_constrained_jax import (
    make_dummy_constraints,
    build_constrained_kkt,
    solve_constrained_qp_cudss,
    solve_constrained_qp_clarabel,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_problem(nx, nu, N, nc, seed):
    """Return (kkt_data, C_np, D_np, d_np) for the constrained QP."""
    prob   = create_random_linear_system(nx=nx, nu=nu, N=N, seed=seed)
    Q_np   = np.stack([prob.Q]  * (N + 1))
    q_np   = np.zeros((N + 1, nx))
    R_np   = np.stack([prob.R]  * N)
    r_np   = np.zeros((N, nu))
    A_np   = np.stack([prob.A]  * N)
    B_np   = np.stack([prob.B]  * N)
    b_np   = np.zeros((N, nx))
    C_np, D_np, d_np = make_dummy_constraints(N, nx, nu, nc=nc, seed=seed)

    kkt = build_constrained_kkt(
        Q_np, q_np, R_np, r_np, A_np, B_np, b_np, prob.x0,
        C_np, D_np, d_np,
    )
    return kkt, C_np, D_np, d_np, prob


def _constraint_viol(z, prob, C_np, D_np, d_np):
    """Max constraint violation  C_k x_k + D_k u_k + d_k  over all t."""
    nx, nu, N = prob.A.shape[0], prob.B.shape[1], prob.N
    xs = np.stack([z[(nx+nu)*k      : (nx+nu)*k + nx]     for k in range(N+1)])
    us = np.stack([z[(nx+nu)*k + nx : (nx+nu)*k + nx + nu] for k in range(N)])
    return max(
        np.max(np.abs(C_np[k] @ xs[k] + D_np[k] @ us[k] + d_np[k]))
        for k in range(N)
    )


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------

def run_one(kkt, C_np, D_np, d_np, prob, *, n_iter, verbose):
    """Run all backends and return (phases_per_backend, z_per_backend)."""
    phases_all: Dict[str, dict] = {}
    z_all:      Dict[str, np.ndarray] = {}

    # Clarabel
    try:
        z_cl, times_cl = solve_constrained_qp_clarabel(kkt, n_iter=n_iter)
        phases_all["clarabel"] = {
            "plan": 0.0, "factorize": 0.0,
            "repeated_solve_mean": float(np.mean(times_cl)),
            "repeated_solve_min":  float(np.min(times_cl)),
            "total_solve_pipeline": float(np.mean(times_cl)),
        }
        z_all["clarabel"] = z_cl
        if verbose:
            print(f"[clarabel] solve(mean {n_iter})={np.mean(times_cl)*1000:.3f} ms")
    except ImportError as e:
        print(f"[skip] clarabel: {e}")

    # CuDSS modes
    try:
        for mode in ("general", "symmetric", "spd_schur"):
            try:
                z_cu, _, phases = solve_constrained_qp_cudss(
                    kkt, mode=mode, n_iter=n_iter, verbose=verbose)
                phases_all[f"cudss/{mode}"] = phases
                z_all[f"cudss/{mode}"] = z_cu
            except Exception as e:
                print(f"[skip] cudss/{mode}: {type(e).__name__}: {e}")
    except ImportError as e:
        print(f"[skip] cudss: {e}")

    return phases_all, z_all


def _print_summary(label, phases_all, z_all, C_np, D_np, d_np, prob):
    print()
    print(f"=== summary :: {label} ===")
    header = (
        f"{'backend':22s}  {'plan(ms)':>10s}  {'fact(ms)':>10s}  "
        f"{'solve_mean(ms)':>14s}  {'solve_min(ms)':>13s}  {'pipeline(ms)':>13s}"
    )
    print(header)
    print("-" * len(header))
    for name, p in phases_all.items():
        print(
            f"{name:22s}  "
            f"{1000*p['plan']:10.3f}  "
            f"{1000*p['factorize']:10.3f}  "
            f"{1000*p['repeated_solve_mean']:14.3f}  "
            f"{1000*p['repeated_solve_min']:13.3f}  "
            f"{1000*p['total_solve_pipeline']:13.3f}"
        )

    if "clarabel" in z_all:
        ref = z_all["clarabel"]
        print()
        print(f"{'backend':22s}  {'||z-z_cl||_inf':>16s}  {'constr_viol':>12s}")
        for name, z in z_all.items():
            err  = float(np.max(np.abs(z - ref)))
            viol = _constraint_viol(z, prob, C_np, D_np, d_np)
            print(f"{name:22s}  {err:16.3e}  {viol:12.3e}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx",     type=int,   default=10,   help="state dim (must be even)")
    parser.add_argument("--nu",     type=int,   default=3,    help="input dim")
    parser.add_argument("--N",      type=int,   default=20,   help="horizon")
    parser.add_argument("--nc",     type=int,   default=1,    help="equality constraints per step")
    parser.add_argument("--seed",   type=int,   default=1)
    parser.add_argument("--n-iter", "--n_iter", type=int,   default=20,   help="timed solve repetitions")
    parser.add_argument("--quiet",  action="store_true")
    args = parser.parse_args(argv)

    kkt, C_np, D_np, d_np, prob = _build_problem(
        args.nx, args.nu, args.N, args.nc, args.seed)

    nz   = kkt["nz"]
    nlam = kkt["nlam"]
    label = (
        f"nx={args.nx} nu={args.nu} N={args.N} nc={args.nc} -> "
        f"nz={nz}  nlam={nlam}  KKT={nz+nlam}×{nz+nlam}  nnz={kkt['K'].nnz}"
    )
    print(f"=== problem :: {label} ===")

    phases_all, z_all = run_one(
        kkt, C_np, D_np, d_np, prob,
        n_iter=args.n_iter, verbose=not args.quiet,
    )
    _print_summary(label, phases_all, z_all, C_np, D_np, d_np, prob)
    return 0


if __name__ == "__main__":
    sys.exit(main())
