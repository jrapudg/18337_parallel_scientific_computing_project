"""
python/bench_cudss_vs_clarabel.py
=================================

Wall-clock benchmark comparing the CuDSS sparse direct solver against
Clarabel on the *equality-only* MPC QP built from
``python.random_linear_system.create_random_linear_system``.

We benchmark CuDSS in three formulations:
  * ``general``   -- full saddle-point with MatrixType.GENERAL  (LU)
  * ``symmetric`` -- full saddle-point with MatrixType.SYMMETRIC (LDL^T,
                     lower-triangle only)
  * ``spd_schur`` -- dual Schur complement S = A H^{-1} A^T, MatrixType.SPD
                     (Cholesky on a smaller system)

and compare against Clarabel solving the same equality-only QP (no
inequality cones).

Run:
    python -m python.bench_cudss_vs_clarabel
or
    python python/bench_cudss_vs_clarabel.py

The script will skip CuDSS modes gracefully if ``cupy`` / ``nvmath`` are
not installed (it'll just print Clarabel timings).
"""

from __future__ import annotations

import argparse
import sys
from typing import Dict, List, Tuple

import numpy as np

from python.random_linear_system import create_random_linear_system
from python.kkt_cudss_solve import (
    build_equality_kkt,
    solve_qp_cudss,
    solve_qp_clarabel_equality_only,
)


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------
def run_one(prob, *, n_iter: int, verbose: bool) -> Tuple[Dict[str, dict], Dict[str, np.ndarray]]:
    """Run all backends on ``prob`` and return (phases_per_mode, z_per_mode)."""
    phases_all: Dict[str, dict] = {}
    z_all: Dict[str, np.ndarray] = {}

    # Clarabel reference (always available)
    try:
        z_ref, phases_cb = solve_qp_clarabel_equality_only(
            prob, n_iter=n_iter, verbose=verbose,
        )
        phases_all["clarabel"] = phases_cb
        z_all["clarabel"] = z_ref
    except ImportError as e:
        print(f"[skip] clarabel: {e}")
        z_ref = None

    # CuDSS modes
    try:
        for mode in ("general", "symmetric", "spd_schur"):
            try:
                z, phases = solve_qp_cudss(
                    prob, mode=mode, n_iter=n_iter, verbose=verbose,
                )
                phases_all[f"cudss/{mode}"] = phases
                z_all[f"cudss/{mode}"] = z
            except Exception as e:                    # pragma: no cover
                print(f"[skip] cudss/{mode}: {type(e).__name__}: {e}")
    except ImportError as e:
        print(f"[skip] cudss: {e}")

    return phases_all, z_all


def _print_summary(label: str, phases_all: Dict[str, dict], z_all: Dict[str, np.ndarray]) -> None:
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

    # Cross-backend solution agreement (uses Clarabel as the reference if present).
    if "clarabel" in z_all:
        ref = z_all["clarabel"]
        print()
        print(f"{'backend':22s}  {'||z - z_clarabel||_inf':>22s}")
        for name, z in z_all.items():
            if name == "clarabel" or z is None:
                continue
            err = float(np.max(np.abs(z - ref)))
            print(f"{name:22s}  {err:22.3e}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=10, help="state dim (must be even)")
    parser.add_argument("--nu", type=int, default=3,  help="input dim")
    parser.add_argument("--N",  type=int, default=20, help="MPC horizon")
    parser.add_argument("--density", type=float, default=1.0, help="A,B sparsity (1.0 = dense)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--n-iter", type=int, default=20, help="timed solve repetitions")
    parser.add_argument("--quiet", action="store_true", help="silence per-backend banners")
    args = parser.parse_args(argv)

    prob = create_random_linear_system(
        nx=args.nx, nu=args.nu, N=args.N,
        density=args.density, seed=args.seed,
    )
    label = f"nx={args.nx} nu={args.nu} N={args.N} -> nz+nλ={(args.nx+args.nu)*args.N+args.nx + args.nx*(args.N+1)}"
    print(f"=== problem :: {label} ===")

    phases_all, z_all = run_one(prob, n_iter=args.n_iter, verbose=not args.quiet)
    _print_summary(label, phases_all, z_all)
    return 0


if __name__ == "__main__":
    sys.exit(main())
