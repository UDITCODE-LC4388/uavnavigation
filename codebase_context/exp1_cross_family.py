import csv
import os
import sys
import time
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from codebase_context import hazard_fields
from codebase_context import search
from codebase_context.classifier import sarle_bimodality_coefficient

def run_cross_family_experiment(trials_per_field=30, eval_start_seed=2000, verbose=True):
    """
    Executes real-time benchmarking across 7 baseline path-planning algorithms
    on real FlyAwareV2 depth-derived hazard fields.
    
    Algorithms evaluated:
      1. A* (Classical heuristic search)
      2. Weighted A* (Static heuristic inflation w=1.5)
      3. Weighted A*-adaptive (Risk-adaptive heuristic inflation)
      4. Theta* (Any-angle path planning with raycasting line-of-sight)
      5. JPS (Jump Point Search with symmetric path pruning)
      6. RRT* (Optimal sampling-based tree search)
      7. Hybrid A* (Kinematically-constrained continuous search)
    """
    print("=" * 70)
    print("Starting Real-Time Cross-Family Baseline Evaluation")
    print("=" * 70)
    
    # Ensure codebase_context directory exists
    os.makedirs("codebase_context", exist_ok=True)
    results_path = "codebase_context/results_cross_family.csv"
    summary_path = "codebase_context/summary_cross_family.csv"
    
    field_types = ["continuous", "bimodal", "mixed"]
    
    # Algorithm dispatch table
    algorithm_factories = [
        ("A*", lambda g, s, d, r: search.astar(g, s, d)),
        ("Weighted A*", lambda g, s, d, r: search.weighted_astar(g, s, d, weight=1.5)),
        ("Weighted A*-adaptive", lambda g, s, d, r: search.adaptive_weighted_astar(g, s, d)),
        ("Theta*", lambda g, s, d, r: search.theta_star(g, s, d)),
        ("JPS", lambda g, s, d, r: search.jump_point_search(g, s, d)),
        ("RRT*", lambda g, s, d, r: search.rrt_star(g, s, d, max_iter=600, rng=r)),
        ("Hybrid A*", lambda g, s, d, r: search.hybrid_astar(g, s, d))
    ]
    
    # Preload dataset cache
    hazard_fields.initialize_dataset_cache()
    
    all_results = []
    total_queries = len(field_types) * trials_per_field * len(algorithm_factories)
    completed_queries = 0
    start_total_time = time.perf_counter()
    
    for field in field_types:
        print(f"\n>>> Benchmarking field type: {field.upper()} ({trials_per_field} trials)")
        for trial in range(trials_per_field):
            seed = eval_start_seed + trial
            rng = np.random.default_rng(seed)
            
            # Generate valid field instance
            grid, start, goal = hazard_fields.generate_valid_field(field, size=80, rng=rng)
            bc = sarle_bimodality_coefficient(grid)
            
            for algo_name, algo_fn in algorithm_factories:
                # Seed a distinct generator for stochastic algorithms per trial
                algo_rng = np.random.default_rng(seed + 1000)
                
                t_start = time.perf_counter()
                path, expansions, success = algo_fn(grid, start, goal, algo_rng)
                t_end = time.perf_counter()
                
                time_ms = (t_end - t_start) * 1000.0
                plen = search.path_length(path)
                haz = search.path_hazard_exposure(path, grid)
                
                record = {
                    "field_type": field,
                    "trial": trial,
                    "algorithm": algo_name,
                    "expansions": expansions,
                    "path_length": plen,
                    "hazard_exposure": haz,
                    "time_ms": time_ms,
                    "success": 1.0 if success and len(path) > 0 else 0.0,
                    "measured_BC": bc
                }
                all_results.append(record)
                completed_queries += 1
                
            if verbose and (trial + 1) % 10 == 0:
                print(f"  [Progress] Field '{field}': {trial + 1}/{trials_per_field} trials completed.")
                
    elapsed_total_s = time.perf_counter() - start_total_time
    print(f"\nAll {completed_queries}/{total_queries} queries completed in {elapsed_total_s:.2f} seconds.")
    
    # 1. Write detailed results CSV
    with open(results_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["field_type", "trial", "algorithm", "expansions", "path_length", "hazard_exposure", "time_ms", "success", "measured_BC"])
        for r in all_results:
            writer.writerow([
                r["field_type"],
                r["trial"],
                r["algorithm"],
                r["expansions"],
                f"{r['path_length']:.2f}",
                f"{r['hazard_exposure']:.2f}",
                f"{r['time_ms']:.2f}",
                r["success"],
                f"{r['measured_BC']:.4f}"
            ])
    print(f"Detailed cross-family results written to: {results_path}")
    
    # 2. Compute aggregated summary statistics and write summary CSV
    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["field_type", "algorithm", "expansions", "path_length", "hazard_exposure", "time_ms", "success_rate"])
        
        print("\n" + "=" * 90)
        print(f"{'Field':<12} | {'Algorithm':<22} | {'Expansions':<16} | {'Path Length':<16} | {'Hazard':<14} | {'Time (ms)':<14} | {'Success':<8}")
        print("-" * 90)
        
        for field in field_types:
            for algo_name, _ in algorithm_factories:
                matching = [r for r in all_results if r["field_type"] == field and r["algorithm"] == algo_name]
                
                exp_vals = [r["expansions"] for r in matching]
                len_vals = [r["path_length"] for r in matching]
                haz_vals = [r["hazard_exposure"] for r in matching]
                time_vals = [r["time_ms"] for r in matching]
                succ_vals = [r["success"] for r in matching]
                
                exp_str = f"{np.mean(exp_vals):.2f}±{np.std(exp_vals):.2f}"
                len_str = f"{np.mean(len_vals):.2f}±{np.std(len_vals):.2f}"
                haz_str = f"{np.mean(haz_vals):.2f}±{np.std(haz_vals):.2f}"
                time_str = f"{np.mean(time_vals):.2f}±{np.std(time_vals):.2f}"
                succ_rate = f"{np.mean(succ_vals) * 100:.1f}%"
                
                writer.writerow([field, algo_name, exp_str, len_str, haz_str, time_str, succ_rate])
                print(f"{field:<12} | {algo_name:<22} | {exp_str:<16} | {len_str:<16} | {haz_str:<14} | {time_str:<14} | {succ_rate:<8}")
                
        print("=" * 90)
        
    print(f"Summary table successfully written to: {summary_path}")

if __name__ == '__main__':
    run_cross_family_experiment()
