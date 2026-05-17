import pandas as pd
import matplotlib.pyplot as plt
import io
import os
import argparse

def parse_and_plot(input_file, save_plots=False):
    if not os.path.exists(input_file):
        print(f"Error: File '{input_file}' not found.")
        return

    with open(input_file, 'r') as f:
        content = f.read()

    # Extract CSV block using the tags
    try:
        # Handling potential variations in tag names from previous steps
        if "---BENCHMARK_DATA_START---" in content:
            raw_data = content.split("---BENCHMARK_DATA_START---")[1].split("---BENCHMARK_DATA_END---")[0]
        else:
            raw_data = content.split("---BENCHMARK_HORIZON_START---")[1].split("---BENCHMARK_HORIZON_END---")[0]
            
        df = pd.read_csv(io.StringIO(raw_data.strip()))
    except (IndexError, pd.errors.EmptyDataError):
        print("Error: Could not find valid benchmark data tags in the file.")
        return

    # Visual configuration (kept from your template)
    styles = {
        "Clarabel": ("black", "x", "--"),
        "Riccati-Seq-CPU": ("#dac509", "s", "-"),
        "Riccati-Par-CPU": ("#fbff07", "o", "--"),
        "Riccati-Seq-GPU": ("#ec0808", "s", "-"),
        "Riccati-Par-GPU": ("#f88706bc", "^", "--"),
        "CuDSS-general": ("#21eeee", "o", "-"),
        "CuDSS-symmetric": ("#08fa1d", "D", "-"),
        "CuDSS-spd_schur": ("#2ca02c", "*", "-")
    }

    # Now we iterate over unique state/control dimension pairs
    dim_pairs = sorted(df['nx_nu'].unique())
    
    for dim in dim_pairs:
        plt.figure(figsize=(12, 7))
        subset = df[df['nx_nu'] == dim]
        
        # Plot each algorithm found in the data for this specific dimension
        for algo in subset['algo'].unique():
            color, marker, ls = styles.get(algo, (None, "o", "-"))
            # Sort by N to ensure the lines connect in order
            data = subset[subset['algo'] == algo].sort_values("N")
            
            plt.plot(data['N'], data['ms'], label=algo, 
                    color=color, marker=marker, linestyle=ls, markersize=8, linewidth=1.5)

        plt.xscale('log') # Usually N scales exponentially in benchmarks
        plt.yscale('log')
        plt.grid(True, which="both", ls="-", alpha=0.2)
        
        plt.title(f"MPC Solve Time Comparison (Dim $n_x + n_u$ = {dim})", fontsize=14, fontweight='bold')
        plt.xlabel("Horizon (N) [Log Scale]", fontsize=12)
        plt.ylabel("Execution Time (ms) [Log Scale]", fontsize=12)
        plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), frameon=True)
        plt.tight_layout()
        
        if save_plots:
            filename = f"benchmark_dim_{dim}.png"
            plt.savefig(filename, dpi=300)
            print(f"Saved plot: {filename}")
        else:
            plt.show()
        
        plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parse MPC benchmark logs and generate plots.")
    parser.add_argument("file", help="Path to the terminal log file (e.g., results.txt)")
    parser.add_argument("--save", action="store_true", help="Save plots as PNG files instead of showing them.")
    
    args = parser.parse_args()
    parse_and_plot(args.file, save_plots=args.save)