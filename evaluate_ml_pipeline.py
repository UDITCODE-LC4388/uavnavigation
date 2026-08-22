import os
import time
import joblib
import numpy as np
import pandas as pd
import torch
from codebase_context import search, hazard_fields
from codebase_context.classifier import sarle_bimodality_coefficient
from train_classifier import extract_map_features
from train_neural_policy import FineTunedPolicyNet
from dataset_loader import extract_state_observation, MapDatasetLoader

def evaluate_full_ml_pipeline(num_sim_trials=30):
    print("=" * 80)
    print("Evaluating Integrated Machine Learning Pipeline for UAV Navigation")
    print("=" * 80)
    
    # 1. Evaluate Field Classifier
    classifier_path = "best_field_classifier.joblib"
    if os.path.exists(classifier_path):
        saved_clf = joblib.load(classifier_path)
        clf = saved_clf["model"]
        print(f"\n[1/3] Field Classifier loaded: {saved_clf['model_name']} (Macro F1: {saved_clf['macro_f1']*100:.2f}%)")
    else:
        print("[1/3] Field classifier checkpoint not found. Running training first...")
        from train_classifier import train_and_evaluate_classifiers
        train_and_evaluate_classifiers()
        saved_clf = joblib.load(classifier_path)
        clf = saved_clf["model"]
        
    # 2. Evaluate Neural Navigation Policy
    policy_path = "neural_policy_expert.pt"
    if not os.path.exists(policy_path):
        print("\n[2/3] Neural policy checkpoint not found. Running training first...")
        from train_neural_policy import finetune_neural_policy
        finetune_neural_policy()
        
    policy_ckpt = torch.load(policy_path, weights_only=False)
    hidden_dim = policy_ckpt.get("hidden_dim", 256)
    num_res_blocks = policy_ckpt.get("num_res_blocks", 3)
    policy_net = FineTunedPolicyNet(input_dim=30, hidden_dim=hidden_dim, output_dim=8, num_res_blocks=num_res_blocks, dropout_rate=0.0)
    policy_net.load_state_dict(policy_ckpt["model_state_dict"])
    policy_net.eval()
    print(f"\n[2/3] Fine-Tuned Neural Navigation Policy loaded (Action Top-1 Acc: {policy_ckpt['top1_acc']*100:.2f}%, Top-2 Acc: {policy_ckpt['top2_acc']*100:.2f}%)")
    
    # 3. Closed-Loop Simulation on Real FlyAwareV2 Maps
    print(f"\n[3/3] Running Closed-Loop Simulation Across Field Types ({num_sim_trials} trials/field)...")
    field_types = ["continuous", "bimodal", "mixed"]
    results = []
    
    for field in field_types:
        print(f"\n>>> Simulating in {field.upper()} hazard regimes...")
        for trial in range(num_sim_trials):
            seed = 2000 + trial
            rng = np.random.default_rng(seed)
            grid, start, goal = hazard_fields.generate_valid_field(field, size=80, rng=rng)
            
            # Predict field regime using ML classifier
            feat = extract_map_features(grid).reshape(1, -1)
            pred_class_idx = clf.predict(feat)[0]
            class_map = {0: "continuous", 1: "bimodal", 2: "mixed"}
            pred_class = class_map.get(pred_class_idx, "mixed")
            
            # Run Neural Policy navigation
            curr = start
            path = [curr]
            max_steps = int(4.0 * search.dist(start, goal))
            step_times = []
            success = False
            
            for step in range(max_steps):
                obs = extract_state_observation(grid, curr, goal)
                t_s = time.perf_counter()
                with torch.no_grad():
                    obs_t = torch.from_numpy(obs).float().unsqueeze(0)
                    logits = policy_net(obs_t)
                    act = torch.argmax(logits, dim=1).item()
                t_e = time.perf_counter()
                step_times.append((t_e - t_s) * 1000.0)
                
                dy, dx = search.NEI8[act]
                ny, nx = curr[0] + dy, curr[1] + dx
                
                if not (0 <= ny < grid.shape[0] and 0 <= nx < grid.shape[1]):
                    # Out of bounds collision
                    break
                if grid[ny, nx] >= 0.85:
                    # Impassable hazard collision
                    break
                    
                curr = (ny, nx)
                path.append(curr)
                
                if curr == goal:
                    success = True
                    break
                    
            plen = search.path_length(path)
            haz = search.path_hazard_exposure(path, grid)
            total_time_ms = sum(step_times)
            
            results.append({
                "field_type": field,
                "trial": trial,
                "algorithm": "Neural Policy (Expert-Cloned)",
                "expansions": len(path) - 1,
                "path_length": plen,
                "hazard_exposure": haz,
                "time_ms": total_time_ms,
                "success": 1.0 if success else 0.0,
                "pred_field_type": pred_class
            })
            
    df_sim = pd.DataFrame(results)
    sim_results_path = "results_neural_policy.csv"
    df_sim.to_csv(sim_results_path, index=False)
    print(f"\nSimulation detailed results saved to: {sim_results_path}")
    
    # Aggregated Summary
    summary_path = "summary_neural_policy.csv"
    summary_rows = []
    print("\n" + "=" * 90)
    print(f"{'Field':<12} | {'Algorithm':<28} | {'Steps':<16} | {'Path Length':<16} | {'Hazard':<14} | {'Time (ms)':<14} | {'Success':<8}")
    print("-" * 90)
    
    for field in field_types:
        matching = df_sim[df_sim["field_type"] == field]
        steps_str = f"{matching['expansions'].mean():.2f}±{matching['expansions'].std():.2f}"
        len_str = f"{matching['path_length'].mean():.2f}±{matching['path_length'].std():.2f}"
        haz_str = f"{matching['hazard_exposure'].mean():.2f}±{matching['hazard_exposure'].std():.2f}"
        time_str = f"{matching['time_ms'].mean():.2f}±{matching['time_ms'].std():.2f}"
        succ_str = f"{matching['success'].mean()*100:.1f}%"
        
        summary_rows.append({
            "field_type": field,
            "algorithm": "Neural Policy (Expert-Cloned)",
            "expansions": steps_str,
            "path_length": len_str,
            "hazard_exposure": haz_str,
            "time_ms": time_str,
            "success_rate": succ_str
        })
        print(f"{field:<12} | {'Neural Policy (Expert)':<28} | {steps_str:<16} | {len_str:<16} | {haz_str:<14} | {time_str:<14} | {succ_str:<8}")
    print("=" * 90)
    
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print(f"Summary table written to: {summary_path}")

if __name__ == "__main__":
    evaluate_full_ml_pipeline()
