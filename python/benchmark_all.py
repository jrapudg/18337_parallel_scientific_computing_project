import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import jax
import time
from typing import List, Tuple
import os

# Assuming these are available in your environment based on your provided context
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

def run_comprehensive_benchmark():
    # Setup results directory
    output_dir = "results"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Problem Dimensions
    N_list = [40, 80, 200, 500, 800, 1000, 2000, 5000]
    dims = [(4, 2), (12, 4), (18, 6), (24, 8), (30, 10), (36, 12)]
    
    n_iter = 10
    results = []

    cpu_dev = jax.devices("cpu")[0]
    gpu_dev = jax.devices("gpu")[0] if jax.devices("gpu") else None

    for N in N_list:
        for nx, nu in dims:
            print(f">>> Benchmarking N={N}, nx={nx}, nu={nu}")
            prob = create_random_linear_system(nx=nx, nu=nu, N=N)
            args_jax = prepare_lqr_riccati_jax(prob)
            total_dim = nx + nu

            # 1. Clarabel Reference (Sequential CPU)
            try:
                _, cb_phases = solve_qp_clarabel_equality_only(prob, n_iter=n_iter, verbose=False)
                results.append({
                    "N": N, "nx_nu": total_dim, "algo": "Clarabel", 
                    "ms": cb_phases['repeated_solve_mean'] * 1000
                })
            except Exception as e:
                print(f"Clarabel failed: {e}")

            # 2. JAX Riccati: CPU Variants (Sequential and Parallel)
            with jax.default_device(cpu_dev):
                # Sequential CPU
                _, _, _, p_seq_cpu, _, _ = lqt_sequential_riccati_solve_jax(*args_jax, n_iter=n_iter, verbose=False, return_phases=True)
                results.append({
                    "N": N, "nx_nu": total_dim, "algo": "Riccati-Seq-CPU", 
                    "ms": p_seq_cpu['total_solve_pipeline'] * 1000
                })
                # Parallel CPU
                try:
                    _, _, _, p_par_cpu, _, _ = lqt_parallel_riccati_solve_jax(*args_jax, n_iter=n_iter, verbose=False, return_phases=True)
                    results.append({
                        "N": N, "nx_nu": total_dim, "algo": "Riccati-Par-CPU", 
                        "ms": p_par_cpu['total_solve_pipeline'] * 1000
                    })
                except Exception as e:
                    print(f"Parallel CPU failed: {e}")

            # 3. JAX Riccati: GPU Variants (Sequential and Parallel)
            if gpu_dev:
                with jax.default_device(gpu_dev):
                    # Sequential GPU
                    try:
                        _, _, _, p_seq_gpu, _, _ = lqt_sequential_riccati_solve_jax(*args_jax, n_iter=n_iter, verbose=False, return_phases=True)
                        results.append({
                            "N": N, "nx_nu": total_dim, "algo": "Riccati-Seq-GPU", 
                            "ms": p_seq_gpu['total_solve_pipeline'] * 1000
                        })
                    except Exception as e:
                        print(f"Sequential GPU failed: {e}")
                    
                    # Parallel GPU
                    try:
                        _, _, _, p_par_gpu, _, _ = lqt_parallel_riccati_solve_jax(*args_jax, n_iter=n_iter, verbose=False, return_phases=True)
                        results.append({
                            "N": N, "nx_nu": total_dim, "algo": "Riccati-Par-GPU", 
                            "ms": p_par_gpu['total_solve_pipeline'] * 1000
                        })
                    except Exception as e:
                        print(f"Parallel GPU failed: {e}")

                # 4. All CuDSS Versions
                for mode in ["general", "symmetric", "spd_schur"]:
                    try:
                        _, cu_phases = solve_qp_cudss(prob, mode=mode, n_iter=n_iter, verbose=False)
                        # We add factorize + solve to see total execution per iteration for sparse solvers
                        results.append({
                            "N": N, "nx_nu": total_dim, "algo": f"CuDSS-{mode}", 
                            "ms": (cu_phases['repeated_solve_mean'] + cu_phases['factorize']) * 1000
                        })
                    except Exception as e:
                        print(f"CuDSS {mode} skipped: {e}")

    # Save CSV data
    df = pd.DataFrame(results)
    csv_path = os.path.join(output_dir, "benchmark_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n[DONE] Data and plots saved in the '{output_dir}' folder.")
    return df, output_dir

def plot_benchmarks(df, output_dir):
    N_list = sorted(df['N'].unique())
    styles = {
        "Clarabel": ("black", "x", "--"),
        "Riccati-Seq-CPU": ("blue", "s", "-"),
        "Riccati-Par-CPU": ("blue", "o", "--"),
        "Riccati-Seq-GPU": ("cyan", "s", "-"),
        "Riccati-Par-GPU": ("cyan", "^", "--"),
        "CuDSS-general": ("red", "o", "-"),
        "CuDSS-symmetric": ("orange", "D", "-"),
        "CuDSS-spd_schur": ("green", "*", "-")
    }

    for N in N_list:
        plt.figure(figsize=(12, 8))
        subset = df[df['N'] == N]
        
        for algo in subset['algo'].unique():
            color, marker, ls = styles.get(algo, (None, "o", "-"))
            algo_data = subset[subset['algo'] == algo].sort_values("nx_nu")
            plt.plot(algo_data['nx_nu'], algo_data['ms'], label=algo, 
                     color=color, marker=marker, linestyle=ls, linewidth=2, markersize=8)
        
        plt.yscale('log')
        plt.title(f"MPC Solve Time Comparison (Horizon N={N})", fontsize=14)
        plt.xlabel("State + Input Dimension (nx + nu)", fontsize=12)
        plt.ylabel("Execution Time (ms) [Log Scale]", fontsize=12)
        plt.grid(True, which="both", ls="--", alpha=0.5)
        plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
        plt.tight_layout()
        
        plot_path = os.path.join(output_dir, f"plot_N_{N}.png")
        plt.savefig(plot_path, dpi=300)
        plt.close()

if __name__ == "__main__":
    os.environ["JAX_COMPILATION_CACHE_DIR"] = "./jax_cache"
    data_df, folder = run_comprehensive_benchmark()
    plot_benchmarks(data_df, folder)