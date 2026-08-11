import csv
import time
import numpy as np
from drl_env import HazardGridEnv
from drl_agent import MLPPolicy
from codebase_context.classifier import sarle_bimodality_coefficient
from codebase_context.search import path_length, path_hazard_exposure

def evaluate():
    print("Starting DRL policy evaluation...")
    
    # Initialize environment and agent
    env = HazardGridEnv(size=80, lambda_reward=2.0)
    agent = MLPPolicy(input_dim=30, hidden_dim=32, output_dim=8)
    
    checkpoint_path = "drl_policy_checkpoint.npz"
    try:
        agent.load(checkpoint_path)
        print(f"Policy checkpoint loaded successfully from {checkpoint_path}")
    except Exception as e:
        print(f"Error loading checkpoint {checkpoint_path}: {e}")
        return
        
    results_path = "results_drl.csv"
    summary_path = "summary_drl.csv"
    
    field_types = ["continuous", "bimodal", "mixed"]
    trials_per_field = 30
    eval_start_seed = 2000
    
    results = []
    
    for field in field_types:
        print(f"Evaluating on {field} fields...")
        for trial in range(trials_per_field):
            # Unique seed for each trial
            seed = eval_start_seed + trial
            rng = np.random.default_rng(seed)
            
            # Reset environment
            state = env.reset(kind=field, rng=rng)
            bc = sarle_bimodality_coefficient(env.grid)
            
            done = False
            inference_times = []
            
            while not done:
                # Measure inference time only
                t_start = time.perf_counter()
                action, _ = agent.select_action(state, rng=rng)
                t_end = time.perf_counter()
                inference_times.append(t_end - t_start)
                
                # Take environment step
                state, reward, done, info = env.step(action)
                
            success = info.get("success", False)
            total_inference_ms = sum(inference_times) * 1000.0
            
            # Calculate path length and hazard exposure using standard functions
            plen = path_length(env.path)
            haz = path_hazard_exposure(env.path, env.grid)
            steps = len(env.path) - 1
            
            results.append({
                "field_type": field,
                "trial": trial,
                "algorithm": "DRL",
                "expansions": steps,
                "path_length": plen,
                "hazard_exposure": haz,
                "time_ms": total_inference_ms,
                "success": 1.0 if success else 0.0,
                "measured_BC": bc
            })
            
    # Write detailed results
    with open(results_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["field_type", "trial", "algorithm", "expansions", "path_length", "hazard_exposure", "time_ms", "success", "measured_BC"])
        for r in results:
            writer.writerow([
                r["field_type"], r["trial"], r["algorithm"], r["expansions"],
                f"{r['path_length']:.2f}", f"{r['hazard_exposure']:.2f}",
                f"{r['time_ms']:.2f}", r["success"], f"{r['measured_BC']:.4f}"
            ])
            
    print(f"Detailed evaluation results saved to {results_path}")
    
    # Compute summaries
    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["field_type", "algorithm", "expansions", "path_length", "hazard_exposure", "time_ms", "success_rate"])
        
        for field in field_types:
            field_results = [r for r in results if r["field_type"] == field]
            
            exps = [r["expansions"] for r in field_results]
            lengths = [r["path_length"] for r in field_results]
            hazards = [r["hazard_exposure"] for r in field_results]
            times = [r["time_ms"] for r in field_results]
            successes = [r["success"] for r in field_results]
            
            exp_str = f"{np.mean(exps):.2f}±{np.std(exps):.2f}"
            len_str = f"{np.mean(lengths):.2f}±{np.std(lengths):.2f}"
            haz_str = f"{np.mean(hazards):.2f}±{np.std(hazards):.2f}"
            time_str = f"{np.mean(times):.2f}±{np.std(times):.2f}"
            succ_rate = f"{np.mean(successes) * 100:.1f}%"
            
            writer.writerow([field, "DRL", exp_str, len_str, haz_str, time_str, succ_rate])
            
    print(f"Evaluation summary saved to {summary_path}")

if __name__ == '__main__':
    evaluate()
