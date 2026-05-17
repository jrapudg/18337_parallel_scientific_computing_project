"""
python/bench_riccati_cpu_gpu.py
==============================

Wall-clock benchmark of the JAX Riccati solvers from
``python.kkt_riccati_solve`` on the equality-only MPC QP built from
``python.random_linear_system.create_random_linear_system``, with a
Clarabel reference solve for cross-checking.

For a single (nx, nu, N) problem we run all four
``(device, mode)`` combinations:

  * cpu  /  sequential  -- O(N) ``lax.scan``
  * cpu  /  parallel    -- O(log N) ``lax.associative_scan``
  * gpu  /  sequential
  * gpu  /  parallel

Plus Clarabel on the equality-only QP (no control bounds), so the
Riccati primals can be diffed against ``z_clarabel`` in the same primal
layout ``[(x_k, u_k) for k=0..N-1] + [x_N]`` used by
``python/kkt_cudss_solve.py``.

Device placement is enforced via ``with jax.default_device(...)`` so a
single process can compare them directly (mirrors the pattern in
``notebooks/cudss_lqt_benchmark.ipynb``).  If no GPU is visible
(``jax.devices('gpu')`` raises) the GPU rows are skipped.

Run (mirrors the ``bench_cudss_vs_clarabel`` CLI):
    python -m python.bench_riccati_cpu_gpu --nx 60 --nu 12 --N 100 --n-iter 50
or
    python python/bench_riccati_cpu_gpu.py --nx 10 --nu 3 --N 200
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Enable JAX persistent compile cache before importing jax.
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "./jax_cache")

import jax

jax.config.update("jax_enable_x64", False)
jax.config.update("jax_compilation_cache_dir", "./jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

from python.random_linear_system import LinearSystemProblem, create_random_linear_system
from python.kkt_riccati_solve import (
    lqt_parallel_riccati_solve_jax,
    lqt_sequential_riccati_solve_jax,
    prepare_lqr_riccati_jax,
)
from python.kkt_cudss_solve import solve_qp_clarabel_equality_only


# ---------------------------------------------------------------------------
# Device discovery
# ---------------------------------------------------------------------------
def _try_get_device(kind: str) -> Optional[jax.Device]:
    """Return the first device of ``kind`` (``'cpu'``/``'gpu'``) or ``None``."""
    try:
        devs = jax.devices(kind)
    except RuntimeError:
        return None
    if not devs:
        return None
    return devs[0]


# ---------------------------------------------------------------------------
# Pack Riccati (xs, us) into the same z layout as Clarabel / CuDSS
# ---------------------------------------------------------------------------
def _pack_z(prob: LinearSystemProblem, xs, us) -> np.ndarray:
    """Pack ``[(x_k, u_k) for k=0..N-1] + [x_N]`` into a flat ``z`` vector.

    ``xs`` has shape ``[N+1, nx]`` (states including the terminal),
    ``us`` has shape ``[N, nu]``.  This matches the primal layout used by
    ``solve_qp_clarabel_equality_only`` and ``solve_qp_cudss``.
    """
    nx = int(prob.A.shape[0])
    nu = int(prob.B.shape[1])
    N = int(prob.N)
    xs_np = np.asarray(xs)
    us_np = np.asarray(us)
    stride = nx + nu
    z = np.empty(nx * (N + 1) + nu * N, dtype=np.float64)
    for k in range(N):
        z[k * stride : k * stride + nx] = xs_np[k]
        z[k * stride + nx : (k + 1) * stride] = us_np[k]
    z[N * stride : N * stride + nx] = xs_np[N]
    return z


# ---------------------------------------------------------------------------
# One (device, mode) measurement
# ---------------------------------------------------------------------------
def _run_one(
    args_jax: Tuple,
    *,
    prob: LinearSystemProblem,
    mode: str,
    device: jax.Device,
    n_iter: int,
    verbose: bool,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Run one solver on ``device`` and return ``(phases, z_packed)``."""
    solver = {
        "sequential": lqt_sequential_riccati_solve_jax,
        "parallel": lqt_parallel_riccati_solve_jax,
    }[mode]

    # Move the inputs onto the target device so we don't pay PCIe transfer
    # inside the timed region.
    args_dev = tuple(jax.device_put(a, device) for a in args_jax)

    with jax.default_device(device):
        Tn, D, mean_bwfw, phases, xs, us = solver(
            *args_dev,
            n_iter=n_iter,
            verbose=verbose,
            return_phases=True,
        )

    phases["device"] = str(device)
    phases["device_kind"] = device.platform
    phases["mode"] = mode
    phases["T"] = int(Tn)
    phases["nx"] = int(D)
    z = _pack_z(prob, xs, us)
    return phases, z


# ---------------------------------------------------------------------------
# Pretty-printer
# ---------------------------------------------------------------------------
def _print_summary(
    label: str,
    rows: List[Dict[str, Any]],
    z_all: Dict[str, np.ndarray],
    clarabel_phases: Optional[Dict[str, Any]],
) -> None:
    print()
    print(f"=== summary :: {label} ===")
    header = (
        f"{'backend':22s}  {'bw_mean(ms)':>11s}  {'fw_mean(ms)':>11s}  "
        f"{'total(ms)':>10s}"
    )
    print(header)
    print("-" * len(header))
    if clarabel_phases is not None:
        # Clarabel has no bw/fw split; show its single per-solve mean
        # under both columns blank and the wall-clock mean under "total".
        print(
            f"{'clarabel':22s}  "
            f"{'-':>11s}  "
            f"{'-':>11s}  "
            f"{1000*clarabel_phases['repeated_solve_mean']:>10.3f}"
        )
    for r in rows:
        name = f"{r['device_kind']}/{r['mode']}"
        print(
            f"{name:22s}  "
            f"{1000*r['backward_mean']:>11.3f}  "
            f"{1000*r['forward_mean']:>11.3f}  "
            f"{1000*r['total_solve_pipeline']:>10.3f}"
        )

    # Cross-backend solution agreement (Clarabel as reference).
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
def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=10, help="state dim (must be even)")
    parser.add_argument("--nu", type=int, default=3,  help="input dim")
    parser.add_argument("--N",  type=int, default=20, help="MPC horizon")
    parser.add_argument("--density", type=float, default=1.0, help="A,B sparsity (1.0 = dense)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--n-iter", type=int, default=20, help="timed solve repetitions")
    parser.add_argument("--no-cpu",      action="store_true", help="skip CPU rows")
    parser.add_argument("--no-gpu",      action="store_true", help="skip GPU rows")
    parser.add_argument("--no-clarabel", action="store_true", help="skip Clarabel reference")
    parser.add_argument("--quiet",       action="store_true", help="silence per-run banners")
    args = parser.parse_args(argv)

    devices: List[jax.Device] = []
    if not args.no_cpu:
        cpu = _try_get_device("cpu")
        if cpu is not None:
            devices.append(cpu)
    if not args.no_gpu:
        gpu = _try_get_device("gpu")
        if gpu is not None:
            devices.append(gpu)
        else:
            print("[info] no GPU visible to JAX -- skipping GPU rows")

    if not devices and args.no_clarabel:
        print(
            "error: nothing to run (devices empty and --no-clarabel set)",
            file=sys.stderr,
        )
        return 1

    print("=== JAX devices ===")
    for d in devices:
        print(f"  {d}  (platform={d.platform})")

    prob = create_random_linear_system(
        nx=args.nx, nu=args.nu, N=args.N,
        density=args.density, seed=args.seed,
    )
    label = (
        f"nx={args.nx} nu={args.nu} N={args.N} -> "
        f"nz+nlam={(args.nx+args.nu)*args.N+args.nx + args.nx*(args.N+1)}"
    )
    print(f"=== problem :: {label} ===")

    args_jax = prepare_lqr_riccati_jax(prob)

    rows: List[Dict[str, Any]] = []
    z_all: Dict[str, np.ndarray] = {}
    clarabel_phases: Optional[Dict[str, Any]] = None

    # ---- Clarabel reference (CPU, no control bounds) -----------------------
    if not args.no_clarabel:
        try:
            z_ref, clarabel_phases = solve_qp_clarabel_equality_only(
                prob, n_iter=args.n_iter, verbose=not args.quiet,
            )
            z_all["clarabel"] = z_ref
        except ImportError as e:
            print(f"[skip] clarabel: {e}")
            clarabel_phases = None

    # ---- Riccati: every (device, mode) -------------------------------------
    for dev in devices:
        for mode in ("sequential", "parallel"):
            if not args.quiet:
                print(f"--- dev={dev}  mode={mode} ---")
            try:
                row, z = _run_one(
                    args_jax,
                    prob=prob,
                    mode=mode,
                    device=dev,
                    n_iter=args.n_iter,
                    verbose=not args.quiet,
                )
            except Exception as e:                              # pragma: no cover
                print(f"[skip] dev={dev} {mode}: {type(e).__name__}: {e}")
                continue
            rows.append(row)
            z_all[f"{row['device_kind']}/{row['mode']}"] = z

    _print_summary(label, rows, z_all, clarabel_phases)
    return 0


if __name__ == "__main__":
    sys.exit(main())
