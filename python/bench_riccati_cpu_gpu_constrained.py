"""
python/bench_riccati_cpu_gpu_constrained.py
==========================================

Wall-clock benchmark of the constrained JAX Riccati solvers from
``python.riccati_constrained_jax`` on the equality-constrained TV-LQR QP:

    min  sum_t  0.5 x_t' Q x_t + 0.5 u_t' R u_t
    s.t. x_{t+1} = A x_t + B u_t
         D_t u_t = 0                 (nc equality constraints per step)

For a single (nx, nu, N, nc) problem we run all four (device, mode) combos:

  * cpu / sequential  -- O(N)     tvlqr_constrained
  * cpu / parallel    -- O(log N) tvlqr_gpu_constrained
  * gpu / sequential
  * gpu / parallel

Plus CuDSS/symmetric and Clarabel as reference solvers.

Note: the parallel Riccati uses unconstrained intermediate P values (as
documented in riccati_constrained_jax.py), so its cost may differ slightly
from the CuDSS/Clarabel optimal.  Both still satisfy the equality constraints.

Run:
    python -m python.bench_riccati_cpu_gpu_constrained
    python -m python.bench_riccati_cpu_gpu_constrained --nx 12 --nu 4 --N 100 --nc 2 --n-iter 50
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "./jax_cache")

import jax
import jax.numpy as jnp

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


# ---------------------------------------------------------------------------
# Device discovery
# ---------------------------------------------------------------------------

def _try_get_device(kind: str) -> Optional[jax.Device]:
    try:
        devs = jax.devices(kind)
    except RuntimeError:
        return None
    return devs[0] if devs else None


# ---------------------------------------------------------------------------
# Problem construction
# ---------------------------------------------------------------------------

def _build_arrays(prob, nc: int, seed: int):
    nx, nu, N = prob.A.shape[0], prob.B.shape[1], prob.N
    Q_np  = np.stack([prob.Q] * (N + 1))
    q_np  = np.zeros((N + 1, nx))
    R_np  = np.stack([prob.R] * N)
    r_np  = np.zeros((N, nu))
    F_np  = np.zeros((N, nx, nu))
    A_np  = np.stack([prob.A] * N)
    B_np  = np.stack([prob.B] * N)
    b_np  = np.zeros((N, nx))
    C_np, D_np, d_np = make_dummy_constraints(N, nx, nu, nc=nc, seed=seed)
    return (Q_np, q_np, R_np, r_np, F_np, A_np, B_np, b_np, C_np, D_np, d_np)


# ---------------------------------------------------------------------------
# Pack Riccati gains → trajectory → z (same layout as CuDSS/Clarabel)
# ---------------------------------------------------------------------------

def _simulate_and_pack(Pi, pi, prob, arrs) -> np.ndarray:
    """Simulate u_k = Pi[k] x_k + pi[k] forward from x0, return packed z."""
    nx, nu, N = prob.A.shape[0], prob.B.shape[1], prob.N
    _, _, _, _, _, A_np, B_np, b_np = arrs[:8]
    xs = np.zeros((N + 1, nx))
    us = np.zeros((N, nu))
    xs[0] = prob.x0
    for k in range(N):
        us[k] = np.array(Pi[k]) @ xs[k] + np.array(pi[k])
        xs[k+1] = A_np[k] @ xs[k] + B_np[k] @ us[k] + b_np[k]
    stride = nx + nu
    z = np.empty(nx * (N + 1) + nu * N)
    for k in range(N):
        z[k*stride : k*stride + nx]   = xs[k]
        z[k*stride + nx : (k+1)*stride] = us[k]
    z[N*stride : N*stride + nx] = xs[N]
    return z


def _constraint_viol(z, prob, C_np, D_np, d_np):
    nx, nu, N = prob.A.shape[0], prob.B.shape[1], prob.N
    xs = np.stack([z[(nx+nu)*k      : (nx+nu)*k + nx]      for k in range(N+1)])
    us = np.stack([z[(nx+nu)*k + nx : (nx+nu)*k + nx + nu]  for k in range(N)])
    return max(
        np.max(np.abs(C_np[k] @ xs[k] + D_np[k] @ us[k] + d_np[k]))
        for k in range(N)
    )


# ---------------------------------------------------------------------------
# One (device, mode) measurement
# ---------------------------------------------------------------------------

def _run_one(j_args, *, mode, device, n_iter, verbose):
    solver = {"sequential": tvlqr_constrained,
              "parallel":   tvlqr_gpu_constrained}[mode]

    args_dev = tuple(jax.device_put(a, device) for a in j_args)

    with jax.default_device(device):
        # warmup / JIT compile
        out = solver(*args_dev)
        jax.block_until_ready(out)

        t0 = time.perf_counter()
        for _ in range(n_iter):
            jax.block_until_ready(solver(*args_dev))
        mean_ms = (time.perf_counter() - t0) / n_iter * 1e3

    Pi, pi = np.array(out[0]), np.array(out[1])

    phases = {
        "device":       str(device),
        "device_kind":  device.platform,
        "mode":         mode,
        "solve_mean_ms": mean_ms,
    }
    if verbose:
        print(f"[{device.platform}/{mode}] solve(mean {n_iter})={mean_ms:.3f} ms")
    return phases, Pi, pi


# ---------------------------------------------------------------------------
# Pretty-printer
# ---------------------------------------------------------------------------

def _print_summary(label, rows, z_all, ref_phases, C_np, D_np, d_np, prob):
    print()
    print(f"=== summary :: {label} ===")

    # --- Timing table -------------------------------------------------------
    header = (
        f"{'backend':26s}  {'plan(ms)':>10s}  {'fact(ms)':>10s}  "
        f"{'solve_mean(ms)':>14s}  {'solve_min(ms)':>13s}  {'pipeline(ms)':>13s}"
    )
    print(header)
    print("-" * len(header))

    def _fmt_row(name, plan, fact, mean, smin, pipeline):
        def _f(v): return f"{v:10.3f}" if v is not None else f"{'—':>10s}"
        def _g(v): return f"{v:13.3f}" if v is not None else f"{'—':>13s}"
        def _h(v): return f"{v:14.3f}" if v is not None else f"{'—':>14s}"
        print(f"{name:26s}  {_f(plan)}  {_f(fact)}  {_h(mean)}  {_g(smin)}  {_g(pipeline)}")

    for name, p in ref_phases.items():
        plan     = p.get("plan", 0.0) * 1000
        fact     = p.get("factorize", 0.0) * 1000
        mean     = p["repeated_solve_mean"] * 1000
        smin     = p.get("repeated_solve_min", p["repeated_solve_mean"]) * 1000
        pipeline = p.get("total_solve_pipeline", p["repeated_solve_mean"]) * 1000
        _fmt_row(name, plan, fact, mean, smin, pipeline)

    for r in rows:
        name = f"{r['device_kind']}/{r['mode']}"
        ms   = r["solve_mean_ms"]
        _fmt_row(name, None, None, ms, None, ms)

    # --- Accuracy table -----------------------------------------------------
    ref_z = z_all.get("clarabel") if "clarabel" in z_all else next(iter(z_all.values()), None)
    ref_name = "clarabel" if "clarabel" in z_all else next(iter(z_all), "—")

    print()
    print(f"{'backend':26s}  {'||z-' + ref_name + '||_inf':>20s}  {'constr_viol':>12s}")
    print("-" * 64)

    all_names = list(ref_phases.keys()) + [
        f"{r['device_kind']}/{r['mode']}" for r in rows
    ]
    for name in all_names:
        z    = z_all.get(name)
        err  = float(np.max(np.abs(z - ref_z))) if (z is not None and ref_z is not None) else float("nan")
        viol = _constraint_viol(z, prob, C_np, D_np, d_np) if z is not None else float("nan")
        print(f"{name:26s}  {err:>20.3e}  {viol:12.3e}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx",          type=int,   default=10)
    parser.add_argument("--nu",          type=int,   default=3)
    parser.add_argument("--N",           type=int,   default=20)
    parser.add_argument("--nc",          type=int,   default=1,  help="equality constraints per step")
    parser.add_argument("--seed",        type=int,   default=1)
    parser.add_argument("--n-iter", "--n_iter", type=int,   default=20)
    parser.add_argument("--no-cpu",      action="store_true")
    parser.add_argument("--no-gpu",      action="store_true")
    parser.add_argument("--no-clarabel", action="store_true")
    parser.add_argument("--no-cudss",    action="store_true")
    parser.add_argument("--quiet",       action="store_true")
    args = parser.parse_args(argv)

    devices: List[jax.Device] = []
    if not args.no_cpu:
        cpu = _try_get_device("cpu")
        if cpu:
            devices.append(cpu)
    if not args.no_gpu:
        gpu = _try_get_device("gpu")
        if gpu:
            devices.append(gpu)
        else:
            print("[info] no GPU visible to JAX -- skipping GPU rows")

    print("=== JAX devices ===")
    for d in devices:
        print(f"  {d}  (platform={d.platform})")

    prob  = create_random_linear_system(nx=args.nx, nu=args.nu, N=args.N, seed=args.seed)
    arrs  = _build_arrays(prob, nc=args.nc, seed=args.seed)
    to_j  = lambda x: jnp.array(x)
    j_args = tuple(map(to_j, arrs))

    C_np, D_np, d_np = arrs[8], arrs[9], arrs[10]

    kkt = build_constrained_kkt(
        arrs[0], arrs[1], arrs[2], arrs[3], arrs[5], arrs[6], arrs[7], prob.x0,
        C_np, D_np, d_np,
    )

    nz, nlam = kkt["nz"], kkt["nlam"]
    label = (
        f"nx={args.nx} nu={args.nu} N={args.N} nc={args.nc} -> "
        f"nz={nz}  nlam={nlam}  KKT={nz+nlam}×{nz+nlam}  nnz={kkt['K'].nnz}"
    )
    print(f"=== problem :: {label} ===")

    rows:       List[Dict[str, Any]] = []
    z_all:      Dict[str, np.ndarray] = {}
    ref_phases: Dict[str, dict] = {}

    # ---- Clarabel reference ------------------------------------------------
    if not args.no_clarabel:
        try:
            z_cl, times_cl = solve_constrained_qp_clarabel(
                kkt, n_iter=args.n_iter, verbose=not args.quiet)
            ref_phases["clarabel"] = {
                "repeated_solve_mean": float(np.mean(times_cl)),
                "repeated_solve_min":  float(np.min(times_cl)),
            }
            z_all["clarabel"] = z_cl
        except ImportError as e:
            print(f"[skip] clarabel: {e}")

    # ---- CuDSS/symmetric reference -----------------------------------------
    if not args.no_cudss:
        try:
            z_cu, _, phases_cu = solve_constrained_qp_cudss(
                kkt, mode="symmetric", n_iter=args.n_iter, verbose=not args.quiet)
            ref_phases["cudss/symmetric"] = phases_cu
            z_all["cudss/symmetric"] = z_cu
        except Exception as e:
            print(f"[skip] cudss/symmetric: {type(e).__name__}: {e}")

    # ---- JAX Riccati: every (device, mode) ---------------------------------
    for dev in devices:
        for mode in ("sequential", "parallel"):
            if not args.quiet:
                print(f"--- dev={dev}  mode={mode} ---")
            try:
                row, Pi, pi = _run_one(
                    j_args, mode=mode, device=dev,
                    n_iter=args.n_iter, verbose=not args.quiet,
                )
                z = _simulate_and_pack(Pi, pi, prob, arrs)
                rows.append(row)
                z_all[f"{row['device_kind']}/{row['mode']}"] = z
            except Exception as e:
                print(f"[skip] dev={dev} {mode}: {type(e).__name__}: {e}")

    _print_summary(label, rows, z_all, ref_phases, C_np, D_np, d_np, prob)
    return 0


if __name__ == "__main__":
    sys.exit(main())
