import os
import time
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
from dataset_loader import MapDatasetLoader, extract_trajectory_transitions

class ExpertPolicyNet(nn.Module):
    """
    Deep Neural Policy Network for 8-directional UAV path planning:
    Input: 30-dim observation vector (normalized position, 5x5 hazard patch, goal direction/distance)
    Output: 8 logits corresponding to NEI8 movement directions
    """
    def __init__(self, input_dim=30, hidden_dim=128, output_dim=8, dropout_rate=0.1):
        super(ExpertPolicyNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
    def forward(self, x):
        return self.net(x)

def train_neural_policy(num_train_maps=1500, num_test_maps=400, epochs=25, batch_size=256, lr=1e-3):
    print("=" * 75)
    print("Training Deep Imitation Learning Policy on Expert Trajectories")
    print("=" * 75)
    
    loader = MapDatasetLoader("archive.zip")
    
    # 1. Extract Training Data
    print(f"\nLoading and extracting transitions from {num_train_maps} training maps...")
    t0 = time.perf_counter()
    train_samples = loader.load_split_samples("train", max_samples=num_train_maps, rng=42)
    X_train_list, y_train_list = [], []
    for s in train_samples:
        obs, acts = extract_trajectory_transitions(s)
        X_train_list.extend(obs)
        y_train_list.extend(acts)
        
    X_train = np.array(X_train_list, dtype=np.float32)
    y_train = np.array(y_train_list, dtype=np.int64)
    print(f"Extracted {len(X_train)} training transitions in {time.perf_counter() - t0:.2f}s.")
    
    # 2. Extract Testing Data
    print(f"\nLoading and extracting transitions from {num_test_maps} test maps...")
    t0 = time.perf_counter()
    test_samples = loader.load_split_samples("test", max_samples=num_test_maps, rng=99)
    X_test_list, y_test_list = [], []
    for s in test_samples:
        obs, acts = extract_trajectory_transitions(s)
        X_test_list.extend(obs)
        y_test_list.extend(acts)
        
    X_test = np.array(X_test_list, dtype=np.float32)
    y_test = np.array(y_test_list, dtype=np.int64)
    print(f"Extracted {len(X_test)} test transitions in {time.perf_counter() - t0:.2f}s.")
    
    # Action labels matching NEI8: [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]
    action_names = ["NW (-1,-1)", "N (-1,0)", "NE (-1,+1)", "W (0,-1)", "E (0,+1)", "SW (+1,-1)", "S (+1,0)", "SE (+1,+1)"]
    
    # Setup PyTorch DataLoaders
    train_tensor_x = torch.from_numpy(X_train)
    train_tensor_y = torch.from_numpy(y_train)
    test_tensor_x = torch.from_numpy(X_test)
    test_tensor_y = torch.from_numpy(y_test)
    
    train_loader = DataLoader(TensorDataset(train_tensor_x, train_tensor_y), batch_size=batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(TensorDataset(test_tensor_x, test_tensor_y), batch_size=batch_size, shuffle=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"\nTraining on device: {device}")
    
    model = ExpertPolicyNet(input_dim=30, hidden_dim=128, output_dim=8, dropout_rate=0.1).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    
    best_val_acc = 0.0
    best_weights = None
    
    print("\nStarting Training Loop...")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item() * batch_x.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == batch_y).sum().item()
            total += batch_x.size(0)
            
        scheduler.step()
        train_loss = total_loss / total
        train_acc = correct / total
        
        # Validation Evaluation
        model.eval()
        val_correct = 0
        val_total = 0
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
            print(f"Epoch {epoch:2d}/{epochs:2d} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | Val Acc: {val_acc*100:.2f}% (Best: {best_val_acc*100:.2f}%)")
            
    # Load best weights
    model.load_state_dict(best_weights)
    model.eval()
    
    # 3. Final Evaluation & 8-Class Action Confusion Matrix
    print("\nComputing Action Confusion Matrix and Diagnostics on Test Split...")
    all_preds = []
    all_targets = []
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
    
    print("\n" + "=" * 75)
    print(f"Action Prediction Top-1 Accuracy: {top1_acc*100:.2f}%")
    print(f"Action Prediction Top-2 Accuracy: {top2_acc*100:.2f}%")
    print(f"Action Macro F1-Score:           {macro_f1*100:.2f}%")
    print("=" * 75)
    
    # Plot 8x8 Action Confusion Matrix
    cm = confusion_matrix(all_targets, all_preds, labels=list(range(8)))
    cm_norm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-8) * 100.0
    
    plt.figure(figsize=(11, 9))
    annot = np.empty_like(cm, dtype=object)
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            annot[r, c] = f"{cm[r, c]}\n({cm_norm[r, c]:.1f}%)"
            
    sns.heatmap(cm, annot=annot, fmt="", cmap="Blues",
                xticklabels=action_names, yticklabels=action_names)
    plt.title(f"8-Directional Action Confusion Matrix (Neural Navigation Policy)\nTop-1 Acc: {top1_acc*100:.2f}% | Top-2 Acc: {top2_acc*100:.2f}% | Macro F1: {macro_f1*100:.2f}%", fontsize=12, fontweight="bold")
    plt.xlabel("Predicted Direction", fontsize=11)
    plt.ylabel("Ground Truth Expert Direction", fontsize=11)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    cm_img_path = "confusion_matrix_action_policy.png"
    plt.savefig(cm_img_path, dpi=300)
    plt.close()
    print(f"Action confusion matrix plot saved to: {cm_img_path}")
    
    # Save Action Classification Report CSV
    report_dict = classification_report(all_targets, all_preds, target_names=action_names, output_dict=True)
    df_report = pd.DataFrame(report_dict).transpose()
    report_csv_path = "action_classification_report.csv"
    df_report.to_csv(report_csv_path)
    print(f"Action classification report saved to: {report_csv_path}")
    
    # Save PyTorch Checkpoint
    pt_checkpoint_path = "neural_policy_expert.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "top1_acc": top1_acc,
        "top2_acc": top2_acc,
        "macro_f1": macro_f1
    }, pt_checkpoint_path)
    print(f"PyTorch policy checkpoint saved to: {pt_checkpoint_path}")
    
    # Save NumPy weights for zero-dependency inference
    np_checkpoint_path = "neural_policy_expert.npz"
    np_weights = {}
    for name, param in model.named_parameters():
        np_weights[name] = param.detach().cpu().numpy()
    for name, buf in model.named_buffers():
        np_weights[name] = buf.detach().cpu().numpy()
    np.savez(np_checkpoint_path, **np_weights)
    print(f"NumPy inference checkpoint saved to: {np_checkpoint_path}")

if __name__ == "__main__":
    train_neural_policy(num_train_maps=2000, num_test_maps=500, epochs=25, batch_size=256, lr=1e-3)
