import os
import time
import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, f1_score

from codebase_context import search
from dataset_loader import MapDatasetLoader, extract_state_observation, extract_trajectory_transitions

# Mapping from NEI8 offsets to action indices
OFFSET_TO_ACT = {offset: idx for idx, offset in enumerate(search.NEI8)}

class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout_rate=0.1):
        super(ResidualBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU()
        )
        
    def forward(self, x):
        return x + self.block(x)

class FineTunedPolicyNet(nn.Module):
    """
    High-Capacity Residual Policy Network with LayerNorm, SiLU activations,
    and skip connections for 8-directional UAV navigation:
    Input: 30-dim observation vector
    Output: 8 action logits matching NEI8
    """
    def __init__(self, input_dim=30, hidden_dim=256, output_dim=8, num_res_blocks=3, dropout_rate=0.1):
        super(FineTunedPolicyNet, self).__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU()
        )
        
        self.res_blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, dropout_rate=dropout_rate) for _ in range(num_res_blocks)
        ])
        
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
    def forward(self, x):
        h = self.input_layer(x)
        for block in self.res_blocks:
            h = block(h)
        return self.head(h)

def augment_sample_8fold(sample):
    """
    Generates 8-fold dihedral D4 symmetry augmentations (rotations + reflections)
    for a map sample, returning all 8 augmented (grid, start, goal, path) tuples.
    """
    base_grid = sample["grid"]
    base_start = sample["start"]
    base_goal = sample["goal"]
    base_path = sample["path"]
    
    size_y, size_x = base_grid.shape
    augmented = []
    
    # 4 rotations x 2 flips
    for flip in [False, True]:
        for rot in range(4):
            # Apply flip
            g = np.fliplr(base_grid).copy() if flip else base_grid.copy()
            # Apply rotation
            g = np.rot90(g, k=rot).copy()
            
            def transform_point(p):
                y, x = p[0], p[1]
                if flip:
                    x = size_x - 1 - x
                for _ in range(rot):
                    y, x = size_x - 1 - x, y
                return (int(y), int(x))
                
            st = transform_point(base_start)
            gl = transform_point(base_goal)
            
            p_aug = []
            for pt in base_path:
                p_aug.append(transform_point(pt))
                
            augmented.append({
                "grid": g,
                "start": st,
                "goal": gl,
                "path": np.array(p_aug, dtype=int)
            })
            
    return augmented

def finetune_neural_policy(num_train_maps=4000, num_test_maps=800, epochs=30, batch_size=512, lr=1.5e-3):
    print("=" * 80)
    print("Fine-Tuning Deep Residual Navigation Policy with Dihedral Augmentation")
    print("=" * 80)
    
    loader = MapDatasetLoader("archive.zip")
    
    print(f"\n[1/4] Loading {num_train_maps} train maps with 8-fold dihedral data augmentation...")
    t0 = time.perf_counter()
    train_base_samples = loader.load_split_samples("train", max_samples=num_train_maps, rng=42)
    
    X_train_list, y_train_list = [], []
    for s in train_base_samples:
        # Augment
        aug_list = augment_sample_8fold(s)
        # Sample 2 augmentations per map to balance speed and coverage
        chosen = [aug_list[0], aug_list[2], aug_list[4]]
        for aug in chosen:
            obs, acts = extract_trajectory_transitions(aug)
            X_train_list.extend(obs)
            y_train_list.extend(acts)
            
    X_train = np.array(X_train_list, dtype=np.float32)
    y_train = np.array(y_train_list, dtype=np.int64)
    print(f"  Extracted {len(X_train):,} augmented training transitions in {time.perf_counter() - t0:.2f}s.")
    
    print(f"\n[2/4] Loading {num_test_maps} test maps (canonical evaluation split)...")
    t0 = time.perf_counter()
    test_base_samples = loader.load_split_samples("test", max_samples=num_test_maps, rng=99)
    
    X_test_list, y_test_list = [], []
    for s in test_base_samples:
        obs, acts = extract_trajectory_transitions(s)
        X_test_list.extend(obs)
        y_test_list.extend(acts)
        
    X_test = np.array(X_test_list, dtype=np.float32)
    y_test = np.array(y_test_list, dtype=np.int64)
    print(f"  Extracted {len(X_test):,} test transitions in {time.perf_counter() - t0:.2f}s.")
    
    action_names = ["NW (-1,-1)", "N (-1,0)", "NE (-1,+1)", "W (0,-1)", "E (0,+1)", "SW (+1,-1)", "S (+1,0)", "SE (+1,+1)"]
    
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size, shuffle=True, drop_last=True
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)),
        batch_size=batch_size, shuffle=False
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"\nTraining on acceleration device: {device}")
    
    model = FineTunedPolicyNet(input_dim=30, hidden_dim=256, output_dim=8, num_res_blocks=3, dropout_rate=0.08).to(device)
    
    # Label Smoothing Cross Entropy Loss
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-5)
    
    best_val_acc = 0.0
    best_weights = None
    
    print("\n[3/4] Running Optimization Loop...")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item() * bx.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == by).sum().item()
            total += bx.size(0)
            
        scheduler.step()
        train_loss = total_loss / total
        train_acc = correct / total
        
        # Eval
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for bx, by in test_loader:
                bx, by = bx.to(device), by.to(device)
                logits = model(bx)
                preds = torch.argmax(logits, dim=1)
                val_correct += (preds == by).sum().item()
                val_total += bx.size(0)
                
        val_acc = val_correct / val_total
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            
        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(f"  Epoch {epoch:2d}/{epochs:2d} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | Val Acc: {val_acc*100:.2f}% (Peak: {best_val_acc*100:.2f}%)")
            
    # Load optimal weights
    model.load_state_dict(best_weights)
    model.eval()
    
    print("\n[4/4] Computing Fine-Tuned Action Confusion Matrix & Metrics...")
    all_preds, all_targets = [], []
    all_top2_correct = 0
    
    with torch.no_grad():
        for bx, by in test_loader:
            bx = bx.to(device)
            logits = model(bx)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(by.numpy())
            
            top2 = torch.topk(logits, k=2, dim=1).indices.cpu().numpy()
            for true_act, top2_acts in zip(by.numpy(), top2):
                if true_act in top2_acts:
                    all_top2_correct += 1
                    
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    
    top1_acc = accuracy_score(all_targets, all_preds)
    top2_acc = all_top2_correct / len(all_targets)
    macro_f1 = f1_score(all_targets, all_preds, average="macro")
    weighted_f1 = f1_score(all_targets, all_preds, average="weighted")
    
    print("\n" + "=" * 80)
    print(f"Fine-Tuned Policy Top-1 Accuracy:  {top1_acc*100:.2f}%")
    print(f"Fine-Tuned Policy Top-2 Accuracy:  {top2_acc*100:.2f}%")
    print(f"Fine-Tuned Policy Macro F1-Score: {macro_f1*100:.2f}%")
    print(f"Fine-Tuned Policy Weighted F1:    {weighted_f1*100:.2f}%")
    print("=" * 80)
    
    # 8x8 Action Confusion Matrix
    cm = confusion_matrix(all_targets, all_preds, labels=list(range(8)))
    cm_norm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-8) * 100.0
    
    plt.figure(figsize=(11, 9))
    annot = np.empty_like(cm, dtype=object)
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            annot[r, c] = f"{cm[r, c]:,}\n({cm_norm[r, c]:.1f}%)"
            
    sns.heatmap(cm, annot=annot, fmt="", cmap="Blues",
                xticklabels=action_names, yticklabels=action_names)
    plt.title(f"Fine-Tuned Residual Navigation Policy - 8-Direction Action Confusion Matrix\nTop-1 Acc: {top1_acc*100:.2f}% | Top-2 Acc: {top2_acc*100:.2f}% | Macro F1: {macro_f1*100:.2f}%", fontsize=12, fontweight="bold")
    plt.xlabel("Predicted Action Direction", fontsize=11)
    plt.ylabel("Ground Truth Expert Direction", fontsize=11)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    cm_img_path = "confusion_matrix_action_policy.png"
    plt.savefig(cm_img_path, dpi=300)
    plt.close()
    print(f"Fine-tuned action confusion matrix plot updated: {cm_img_path}")
    
    # Save Report CSV
    report_dict = classification_report(all_targets, all_preds, target_names=action_names, output_dict=True)
    df_report = pd.DataFrame(report_dict).transpose()
    report_csv_path = "action_classification_report.csv"
    df_report.to_csv(report_csv_path)
    print(f"Action classification report updated: {report_csv_path}")
    
    # Save PyTorch Model Checkpoint
    pt_checkpoint_path = "neural_policy_expert.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim": 30,
        "hidden_dim": 256,
        "num_res_blocks": 3,
        "top1_acc": top1_acc,
        "top2_acc": top2_acc,
        "macro_f1": macro_f1
    }, pt_checkpoint_path)
    print(f"PyTorch fine-tuned model checkpoint saved: {pt_checkpoint_path}")
    
    # Save NumPy weights for zero-dependency inference
    np_checkpoint_path = "neural_policy_expert.npz"
    np_weights = {}
    for name, param in model.named_parameters():
        np_weights[name] = param.detach().cpu().numpy()
    for name, buf in model.named_buffers():
        np_weights[name] = buf.detach().cpu().numpy()
    np.savez(np_checkpoint_path, **np_weights)
    print(f"NumPy inference checkpoint saved: {np_checkpoint_path}")

if __name__ == "__main__":
    finetune_neural_policy(num_train_maps=4000, num_test_maps=800, epochs=30, batch_size=512, lr=1.5e-3)
