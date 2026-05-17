# CuDSS and PAS benchmark

Parallel control / LQT utilities and CuDSS sparse-direct benchmarks against
Clarabel and a JAX Riccati solver (sequential + Sarkka–Hassan parallel scan).

## Quick start (conda + pip)

Clone the repository:

```bash
git clone git@github.com:jrapudg/PAS_cudss.git
cd PAS_cudss
```

### 1. CPU-only environment (Clarabel + JAX-CPU + Riccati)

```bash
conda env create -f environment.yml
conda activate pas
pip install -e .
```

Verify:

```bash
python -m python.bench_cudss_vs_clarabel  --nx 10 --nu 3 --N 20 --n-iter 5
python -m python.bench_riccati_cpu_gpu    --nx 10 --nu 3 --N 20 --n-iter 5 --no-gpu
```

CuDSS rows will be skipped on CPU-only installs; Clarabel and the JAX-CPU
Riccati paths run unchanged.

### 2. GPU stack (CUDA 12, CuDSS + JAX-GPU)

After step 1, on a host with an NVIDIA driver new enough for CUDA 12.x:

```bash
pip install -e ".[jax-cuda12,gpu-cuda12]"
# or, equivalently:
# pip install -r requirements-gpu.txt
```

This brings in `jax[cuda12]`, `cupy-cuda12x`, and `nvmath-python[cu12]` (the
last is the Python binding to cuDSS used by `python/kkt_cudss_solve.py`).
JAX, CuPy and nvmath wheels bundle the CUDA runtime, so no system-wide CUDA
toolkit install is strictly required.

Check that JAX sees the GPU:

```bash
python -c "import jax; print(jax.devices())"
# expect: [CudaDevice(id=0)]  (and CpuDevice(id=0) on the same host)
```

Now the full benchmarks light up:

```bash
python -m python.bench_cudss_vs_clarabel  --nx 60 --nu 12 --N 100 --n-iter 50
python -m python.bench_riccati_cpu_gpu    --nx 60 --nu 12 --N 100 --n-iter 50
```

### 3. Optional extras

```bash
pip install -e ".[tf]"                       # TensorFlow paths in parallel_control/
pip install -e ".[jupyter]"                  # JupyterLab + ipykernel
pip install -e ".[all-cuda12]"               # everything (TF + JAX/GPU + CuDSS + Jupyter)
```

To register the env as a Jupyter kernel:

```bash
python -m ipykernel install --user --name pas --display-name "Python (pas)"
jupyter lab notebooks/
```

### 4. Julia benchmark (parallel Riccati via PAS scan)

The Julia port lives in `julia/`.  Instantiate the env once:

```bash
julia --project -e 'using Pkg; Pkg.instantiate()'
```

Then run the same Riccati-vs-Clarabel benchmark as the Python bench, using
the matching CLI:

```bash
julia --project julia/pas/bench_riccati_vs_clarabel.jl --nx 60 --nu 12 --N 100 --n-iter 50
```

By default this runs Clarabel (equality-only) plus the sequential and CPU-
parallel (`Base.accumulate`) Riccati passes; the GPU row
(`CUDA.accumulate`) lights up automatically when CUDA.jl is functional.
Toggles: `--no-cpu`, `--no-gpu`, `--no-clarabel`, `--quiet`.

For a fast equivalence check (sequential == CPU PAS == CUDA PAS):

```bash
julia --project julia/pas/test_riccati_pas.jl
```

---

## Running the benchmarks

All benchmark scripts share the same output sentinel format so results can be
parsed and plotted uniformly.

### Unconstrained TV-LQR

Sweeps N × (nx, nu) dimensions and reports timing for every solver.

**Algorithms benchmarked:**

| Algorithm | Description | Python | Julia |
|---|---|:---:|:---:|
| `Clarabel` | Interior-point QP solver (equality-only) | ✓ | ✓ |
| `Riccati-Seq-CPU` | Sequential Riccati (`lax.scan` / scalar loop), CPU | ✓ | ✓ |
| `Riccati-Par-CPU` | Parallel associative scan Riccati, CPU | ✓ | ✓ |
| `Riccati-Seq-GPU` | Sequential Riccati (`lax.scan`), GPU | ✓ | — |
| `Riccati-Par-GPU` | Parallel associative scan Riccati, GPU | ✓ | ✓ |
| `CuDSS-general` | CuDSS LU on full saddle-point KKT | ✓ | ✓ |
| `CuDSS-symmetric` | CuDSS LDL^T on full saddle-point KKT | ✓ | ✓ |
| `CuDSS-spd_schur` | CuDSS Cholesky on Schur complement | ✓ | ✓ |

> Julia uses a custom in-place CUDA kernel for `Riccati-Par-GPU` and does not
> have a sequential GPU pass (`Riccati-Seq-GPU`).

**Python** — `N ∈ [40…4000]`, 6 dimension pairs `(nx, nu)` from `(4,2)` to `(36,12)`:

```bash
python -m python.benchmark_console
```

**Julia** (same sweep, run from repo root):

```bash
julia --project julia/pas/benchmark_console.jl
```

Output is delimited by `---BENCHMARK_DATA_START---` / `---BENCHMARK_DATA_END---`.

---

### Unconstrained TV-LQR — horizon sweep

Fixes two small dimension pairs `(4,2)` and `(12,4)` and sweeps
`N ∈ [40…40000]` to show how solvers scale with horizon length.

**Algorithms benchmarked:** same 8 as the unconstrained sweep above.

**Python:**

```bash
python -m python.benchmark_console_horizon
```

**Julia:**

```bash
julia --project julia/pas/benchmark_console_horizon.jl
```

Output is delimited by `---BENCHMARK_HORIZON_START---` / `---BENCHMARK_HORIZON_END---`.

---

### Equality-constrained TV-LQR (`nc = 1`)

Same N × dimension sweep as the unconstrained case, but with one equality
constraint `C x + D u + d = 0` per time step.

**Algorithms benchmarked:**

| Algorithm | Description | Python | Julia |
|---|---|:---:|:---:|
| `Clarabel` | Interior-point QP solver (equality + zero-cone constraints) | ✓ | ✓ |
| `Riccati-Seq-CPU` | Constrained sequential Riccati with null-space projection, CPU | ✓ | ✓ |
| `Riccati-Par-CPU` | Constrained PAS Riccati with null-space projection, CPU | ✓ | ✓ |
| `Riccati-Seq-GPU` | Constrained sequential Riccati, GPU | ✓ | — |
| `Riccati-Par-GPU` | Constrained PAS Riccati, GPU | ✓ | ✓ |
| `CuDSS-general` | CuDSS LU on augmented saddle-point KKT | ✓ | ✓ |
| `CuDSS-symmetric` | CuDSS LDL^T on augmented saddle-point KKT | ✓ | ✓ |
| `CuDSS-spd_schur` | CuDSS Cholesky on Schur complement | ✓ | ✓ |

#### How the equality constraints are generated

Each constrained benchmark adds `nc` equality constraints per time step of the form:

```
C_k x_k + D_k u_k + d_k = 0,   k = 0, …, N-1
```

The matrices are generated by `make_dummy_constraints` (Python) /
`make_dummy_constraints_jl` (Julia) as follows:

- **`C_k = 0`** — no direct state penalty, so the constraint is purely on the control.
- **`d_k = 0`** — the affine term is zero, so the feasible set always contains `u = 0`.
- **`D_k`** — the first `nc` rows of a random orthogonal matrix in `R^(nu × nu)`,
  drawn independently at each time step from a QR decomposition of a standard
  normal matrix. This guarantees `D_k` has full row rank (`nc ≤ nu` is required).

The constraint therefore reduces to `D_k u_k = 0`, which forces the optimal
control to lie in the null-space of `D_k` at each step.  Feasibility is
trivially guaranteed (zero is always in the feasible set), and the QR
construction ensures the constraint direction is a uniformly random subspace of
`R^nu`, avoiding degenerate or axis-aligned configurations.

The `--nc` flag controls the number of constraint rows (default 1).  The
random seed is fixed (`--seed`, default 0) so all solvers see identical
problems across runs.

**Python:**

```bash
python -m python.benchmark_console_constrained
```

**Julia:**

```bash
julia --project julia/pas/benchmark_console_constrained.jl
```

Output is delimited by `---BENCHMARK_CONSTRAINED_START---` / `---BENCHMARK_CONSTRAINED_END---`.

---

### Equality-constrained TV-LQR — horizon sweep

Fixes `(4,2)` and `(12,4)` and sweeps `N ∈ [40…40000]` for the constrained
problem.

**Algorithms benchmarked:** same 8 as the constrained sweep above.

**Python:**

```bash
python -m python.benchmark_console_horizon_constrained
```

**Julia:**

```bash
julia --project julia/pas/benchmark_console_horizon_constrained.jl
```

Output is delimited by `---BENCHMARK_HORIZON_CONSTRAINED_START---` / `---BENCHMARK_HORIZON_CONSTRAINED_END---`.

---

### CuDSS vs Clarabel — single-problem timing

These scripts benchmark only the sparse direct (CuDSS) and interior-point
(Clarabel) solvers, without the Riccati passes.  Useful for isolating the
cost of the three CuDSS formulations.

**Algorithms benchmarked:** `Clarabel`, `CuDSS-general`, `CuDSS-symmetric`, `CuDSS-spd_schur`.

**Unconstrained (dynamics equality constraints only):**

```bash
python -m python.bench_cudss_vs_clarabel \
    --nx 12 --nu 4 --N 200 --n-iter 20
```

**Equality-constrained (`C x + D u + d = 0` at every step):**

```bash
python -m python.bench_cudss_vs_clarabel_constrained \
    --nx 12 --nu 4 --N 200 --nc 1 --n-iter 20
```

Both scripts report plan / factorize / solve timings for each CuDSS mode and
Clarabel.  The three CuDSS formulations differ in how the KKT system is
presented to the solver:

| Mode | Matrix type | System solved | Notes |
|---|---|---|---|
| `general` | LU | Full saddle-point KKT | largest system, no structure assumed |
| `symmetric` | LDL^T | Full saddle-point KKT (lower triangle) | exploits symmetry, ~2× less fill |
| `spd_schur` | Cholesky | Schur complement `S = A H⁻¹ Aᵀ` | smallest system, requires positive-definite dual |

Common flags:

| Flag | Default | Description |
|---|---|---|
| `--nx` | 10 | State dimension |
| `--nu` | 3 | Input dimension |
| `--N` | 20 | Horizon length |
| `--nc` | 1 | Equality constraints per step (constrained script only) |
| `--n-iter` | 20 | Timed repetitions |
| `--seed` | 1 | RNG seed |
| `--quiet` | false | Suppress per-backend banners |

---

### Single-problem accuracy + timing report

Runs all solvers on one problem instance and prints a two-section table:
timing (plan / factorize / solve mean / solve min / pipeline) and accuracy
(`||z − z_clarabel||_∞` and constraint violation).

**Algorithms benchmarked:** `Clarabel`, `CuDSS-general`, `CuDSS-symmetric`, `CuDSS-spd_schur`,
`cpu/sequential`, `cpu/parallel`, `gpu/sequential` (Python only), `gpu/parallel`.

**Python — unconstrained:**

```bash
python -m python.bench_riccati_cpu_gpu \
    --nx 12 --nu 4 --N 200 --n-iter 20
```

**Python — equality-constrained:**

```bash
python -m python.bench_riccati_cpu_gpu_constrained \
    --nx 12 --nu 4 --N 200 --nc 1 --n-iter 20
```

**Julia — unconstrained:**

```bash
julia --project julia/pas/bench_riccati_vs_clarabel.jl \
    --nx 12 --nu 4 --N 200 --n-iter 20
```

**Julia — equality-constrained:**

```bash
julia --project julia/pas/bench_riccati_vs_clarabel_constrained.jl \
    --nx 12 --nu 4 --N 200 --nc 1 --n-iter 20
```

Common flags (both Python and Julia single-problem scripts):

| Flag | Default | Description |
|---|---|---|
| `--nx` | 10 / 10 | State dimension |
| `--nu` | 3 / 3 | Input dimension |
| `--N` | 20 / 20 | Horizon length |
| `--nc` | — / 1 | Equality constraints per step (constrained scripts only) |
| `--n-iter` | 20 / 20 | Number of timed repetitions |
| `--no-cpu` | false | Skip CPU Riccati rows |
| `--no-gpu` | false | Skip GPU rows |
| `--no-clarabel` | false | Skip Clarabel reference |
| `--no-cudss` | false | Skip CuDSS rows |
| `--quiet` | false | Suppress per-run banners |

---

### Plotting results

The benchmark scripts write a CSV block to stdout delimited by sentinel tags.
Capture the output to a file, then pass it to the matching plot script.

**Unconstrained sweep** — one figure per fixed N (x-axis: nx+nu, y-axis: ms log):

```bash
python -m python.benchmark_console | tee results/bench_unconstrained.txt
python -m python.plot_output_console results/bench_unconstrained.txt --save
# produces benchmark_N_40.png, benchmark_N_80.png, … in the current directory
```

**Horizon sweep** — one figure per dimension pair (x-axis: N log, y-axis: ms log):

```bash
python -m python.benchmark_console_horizon | tee results/bench_horizon.txt
python -m python.plot_output_console_horizon results/bench_horizon.txt --save
# produces benchmark_dim_6.png, benchmark_dim_16.png, …
```

**Constrained sweep** — same plot scripts work after renaming the sentinel tags:

```bash
python -m python.benchmark_console_constrained | tee results/bench_constrained.txt
sed 's/BENCHMARK_CONSTRAINED/BENCHMARK_DATA/g' results/bench_constrained.txt \
    | python -m python.plot_output_console /dev/stdin --save

python -m python.benchmark_console_horizon_constrained | tee results/bench_horizon_constrained.txt
sed 's/BENCHMARK_HORIZON_CONSTRAINED/BENCHMARK_HORIZON/g' results/bench_horizon_constrained.txt \
    | python -m python.plot_output_console_horizon /dev/stdin --save
```

Drop `--save` to display figures interactively instead of writing PNG files.

The `plot_output_console.py` script also accepts any saved log that mixes
benchmark output with other text (e.g. JAX warnings) — it only parses the
lines between the sentinel tags.

---

## What's where

```
python/
  random_linear_system.py               # MPC QP generator + Clarabel reference
  kkt_cudss_solve.py                    # equality-only KKT via CuDSS (3 modes)
  kkt_riccati_solve.py                  # JAX Riccati wrappers (sequential / parallel)
  riccati_jax.py                        # JAX primitives (tvlqr / rollout, CPU+GPU)
  riccati_constrained_jax.py            # constrained Riccati (PAS, CPU+GPU)
  kkt_constrained_solve.py              # constrained KKT builders + Clarabel / CuDSS solvers
  bench_cudss_vs_clarabel.py            # CuDSS modes + Clarabel timing harness
  bench_cudss_vs_clarabel_constrained.py
  bench_riccati_cpu_gpu.py              # unconstrained single-problem accuracy + timing
  bench_riccati_cpu_gpu_constrained.py  # constrained single-problem accuracy + timing
  benchmark_console.py                  # unconstrained sweep (N × dims)
  benchmark_console_horizon.py          # unconstrained horizon sweep
  benchmark_console_constrained.py      # constrained sweep (N × dims)
  benchmark_console_horizon_constrained.py  # constrained horizon sweep
  benchmark_all.py                      # runs all four console benchmarks in sequence

parallel_control/             # legacy / TensorFlow + JAX research code
notebooks/                    # benchmark notebooks
julia/
  random_linear_system.jl     # MPC QP generator + Clarabel reference (Julia)
  pas/
    riccati_pas.jl                           # sequential + PAS Riccati (StaticArrays / CUDA)
    riccati_pas_inplace.jl                   # in-place GPU kernel variant
    kkt_riccati_solve.jl                     # unconstrained adapters, rollout, CuDSS/Clarabel
    kkt_constrained_solve.jl                 # constrained adapters, rollout, CuDSS/Clarabel
    bench_riccati_vs_clarabel.jl             # unconstrained single-problem accuracy + timing
    bench_riccati_vs_clarabel_constrained.jl # constrained single-problem accuracy + timing
    benchmark_console.jl                     # unconstrained sweep (N × dims)
    benchmark_console_horizon.jl             # unconstrained horizon sweep
    benchmark_console_constrained.jl         # constrained sweep (N × dims)
    benchmark_console_horizon_constrained.jl # constrained horizon sweep
    test_riccati_pas.jl                      # sequential == CPU PAS == CUDA PAS equivalence
tests/                        # test suite
```

## Files at the root of the repo

| File | Purpose |
| --- | --- |
| `pyproject.toml` | package metadata + pip extras (`tf`, `jax-cuda12`, `gpu-cuda12`, `jupyter`, `all-cuda12`) |
| `environment.yml` | conda env definition (CPU baseline) |
| `requirements.txt` | flat pip list, CPU baseline |
| `requirements-gpu.txt` | extra pip list for CUDA 12 stack |
| `Project.toml` / `Manifest.toml` | Julia env for `julia/` |

## Notebooks

- `notebooks/linear_demo.ipynb`
- `notebooks/cudss_lqt_benchmark.ipynb`

## Troubleshooting

- **`ModuleNotFoundError: nvmath`** — install the CuDSS extra:
  `pip install "nvmath-python[cu12]"`.
- **`jax.devices('gpu')` raises `RuntimeError`** — `jax[cuda12]` not
  installed *or* the driver doesn't support CUDA 12. Run `nvidia-smi` and
  `pip show jax jaxlib` to diagnose.
- **GPU runs are slower than CPU** — at small `nx` (e.g. 60) or small `N`,
  GPU launch overhead dominates. Increase `--nx` and `--N`, or note that
  consumer NVIDIA cards run fp64 at 1/32 fp32 throughput; the bench scripts
  default to fp64.

