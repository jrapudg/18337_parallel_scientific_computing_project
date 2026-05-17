import numpy as np
import pandas as pd
import time
import os
import sys
import jax
import jax.numpy as jnp

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Standard imports based on your library structure
from python.random_linear_system import create_random_linear_system
from python.kkt_riccati_solve import (
    lqt_parallel_riccati_solve_jax,
    lqt_sequential_riccati_solve_jax,
    prepare_lqr_riccati_jax,
)
from python.kkt_cudss_solve import solve_qp_cudss, solve_qp_clarabel_equality_only

# JAX Configurations
jax.config.update("jax_enable_x64", False)
jax.config.update("jax_compilation_cache_dir", "./jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

def run_horizon_benchmark():
    # 1. Define the Horizon list (Scaling this)
    N_list = [40, 80, 200, 500, 800, 2000, 10000, 40000]
    
    # 2. Limit to the first 3 state/control dimension pairs
    # (4,2) -> total 6 | (12,4) -> total 16 | (18,6) -> total 24
    dims = [(4, 2), (12, 4)]
    
    n_iter = 10
    cpu_dev = jax.devices("cpu")[0]
    gpu_dev = jax.devices("gpu")[0] if jax.devices("gpu") else None

    print("\n---BENCHMARK_HORIZON_START---")
    print("N,nx_nu,algo,ms")
    sys.stdout.flush()

    # Loop through Horizons first
    for N in N_list:
        for nx, nu in dims:
            prob = create_random_linear_system(nx=nx, nu=nu, N=N)
            args_jax = prepare_lqr_riccati_jax(prob)
            total_dim = nx + nu

            # --- 1. Clarabel Reference (CPU) ---
            try:
                _, cb_phases = solve_qp_clarabel_equality_only(prob, n_iter=n_iter, verbose=False)
                print(f"{N},{total_dim},Clarabel,{cb_phases['repeated_solve_mean']*1000:.6f}")
            except Exception: pass

            # --- 2. JAX Riccati: CPU ---
            with jax.default_device(cpu_dev):
                try:
                    _, _, _, p_seq, _, _ = lqt_sequential_riccati_solve_jax(*args_jax, n_iter=n_iter, verbose=False, return_phases=True)
                    print(f"{N},{total_dim},Riccati-Seq-CPU,{p_seq['total_solve_pipeline']*1000:.6f}")
                    
                    _, _, _, p_par, _, _ = lqt_parallel_riccati_solve_jax(*args_jax, n_iter=n_iter, verbose=False, return_phases=True)
                    print(f"{N},{total_dim},Riccati-Par-CPU,{p_par['total_solve_pipeline']*1000:.6f}")
                except Exception: pass

            # --- 3. JAX Riccati & CuDSS: GPU ---
            if gpu_dev:
                with jax.default_device(gpu_dev):
                    try:
                        _, _, _, p_seq_g, _, _ = lqt_sequential_riccati_solve_jax(*args_jax, n_iter=n_iter, verbose=False, return_phases=True)
                        print(f"{N},{total_dim},Riccati-Seq-GPU,{p_seq_g['total_solve_pipeline']*1000:.6f}")
                        
                        _, _, _, p_par_g, _, _ = lqt_parallel_riccati_solve_jax(*args_jax, n_iter=n_iter, verbose=False, return_phases=True)
                        print(f"{N},{total_dim},Riccati-Par-GPU,{p_par_g['total_solve_pipeline']*1000:.6f}")
                    except Exception: pass

                    # Sparse Direct Solvers (GPU)
                    for mode in ["general", "symmetric", "spd_schur"]:
                        try:
                            _, cu_p = solve_qp_cudss(prob, mode=mode, n_iter=n_iter, verbose=False)
                            # Including factorization + solve for total time
                            val = (cu_p['repeated_solve_mean'] + cu_p['factorize']) * 1000
                            print(f"{N},{total_dim},CuDSS-{mode},{val:.6f}")
                        except Exception: pass
            
            sys.stdout.flush()

    print("---BENCHMARK_HORIZON_END---")

if __name__ == "__main__":
    run_horizon_benchmark()