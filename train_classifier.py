import os
import time
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import ndimage
from scipy.stats import skew, kurtosis
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from codebase_context import hazard_fields
from codebase_context.classifier import sarle_bimodality_coefficient
from dataset_loader import MapDatasetLoader

def extract_map_features(grid):
    """
    Extracts a 22-dimensional statistical, spatial, texture, and spectral feature vector
    from a 2D hazard grid map.
    """
    flat = grid.flatten()
    
    # 1. Distributional Moments (7 features)
    mean_val = float(np.mean(flat))
    std_val = float(np.std(flat))
    var_val = float(np.var(flat))
    skew_val = float(skew(flat)) if std_val > 1e-6 else 0.0
    kurt_val = float(kurtosis(flat)) if std_val > 1e-6 else 0.0
    min_val = float(np.min(flat))
    max_val = float(np.max(flat))
    
    # 2. Multimodality & Quantiles (6 features)
    bc_val = float(sarle_bimodality_coefficient(flat))
    q10, q25, q50, q75, q90 = [float(q) for q in np.percentile(flat, [10, 25, 50, 75, 90])]
    
    # 3. Spatial & Texture Features (6 features)
    sobel_y = ndimage.sobel(grid, axis=0)
    sobel_x = ndimage.sobel(grid, axis=1)
    grad_mag = np.hypot(sobel_y, sobel_x)
    mean_grad = float(np.mean(grad_mag))
    std_grad = float(np.std(grad_mag))
    
    laplacian = ndimage.laplace(grid)
    lap_var = float(np.var(laplacian))
    
    high_hazard_ratio = float(np.mean(grid >= 0.70))
    impassable_ratio = float(np.mean(grid >= 0.85))
    free_ratio = float(np.mean(grid <= 0.15))
    
    # 4. Spectral 2D FFT Energy (3 features)
    fft_coeffs = np.fft.fft2(grid)
    fft_shifted = np.fft.fftshift(fft_coeffs)
    power_spectrum = np.abs(fft_shifted) ** 2
    total_energy = float(np.sum(power_spectrum))
    
    h, w = grid.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    r = np.hypot(y - cy, x - cx)
    low_freq_mask = r < (min(h, w) // 4)
    low_freq_energy = float(np.sum(power_spectrum[low_freq_mask]))
    high_freq_energy = float(total_energy - low_freq_energy)
    spectral_ratio = float(high_freq_energy / (total_energy + 1e-8))
    
    features = [
        mean_val, std_val, var_val, skew_val, kurt_val, min_val, max_val,
        bc_val, q10, q25, q50, q75, q90,
        mean_grad, std_grad, lap_var, high_hazard_ratio, impassable_ratio, free_ratio,
        total_energy, spectral_ratio, bc_val * std_val
    ]
    return np.array(features, dtype=np.float32)

def generate_multi_source_dataset(num_per_class=600, split_seed=42):
    """
    Constructs a balanced multi-class dataset across:
    0: Continuous (Smooth graded depth maps & Gaussian mixtures)
    1: Bimodal (Sharp step gradients & high-contrast depth maps)
    2: Mixed (Composite smooth hazard with localized obstacle patches)
    3: Binary Clutter (Grid obstacle maps from map_dataset)
    """
    rng = np.random.default_rng(split_seed)
    hazard_fields.initialize_dataset_cache()
    loader = MapDatasetLoader("archive.zip")
    
    X_list = []
    y_list = []
    
    print(f"Generating balanced dataset ({num_per_class} samples per class across 4 classes)...")
    
    # Class 0: Continuous
    for i in range(num_per_class):
        grid, _, _ = hazard_fields.generate_valid_field("continuous", size=80, rng=rng)
        X_list.append(extract_map_features(grid))
        y_list.append(0)
        
    # Class 1: Bimodal
    for i in range(num_per_class):
        grid, _, _ = hazard_fields.generate_valid_field("bimodal", size=80, rng=rng)
        X_list.append(extract_map_features(grid))
        y_list.append(1)
        
    # Class 2: Mixed
    for i in range(num_per_class):
        grid, _, _ = hazard_fields.generate_valid_field("mixed", size=80, rng=rng)
        X_list.append(extract_map_features(grid))
        y_list.append(2)
        
    # Class 3: Binary Clutter from map_dataset
    clutter_samples = loader.load_split_samples("train", max_samples=num_per_class, rng=rng)
    for s in clutter_samples:
        grid = s["grid"]
        X_list.append(extract_map_features(grid))
        y_list.append(3)
        
    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)
    
    # Stratified Train/Test Split (80% train, 20% test)
    indices = np.arange(len(y))
    rng.shuffle(indices)
    
    split_idx = int(0.8 * len(y))
    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]
    
    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]

def train_and_evaluate_classifiers():
    print("=" * 80)
    print("Training Machine Learning Field Classifiers on Multi-Source Datasets")
    print("=" * 80)
    
    t0 = time.perf_counter()
    X_train, y_train, X_test, y_test = generate_multi_source_dataset(num_per_class=600, split_seed=42)
    print(f"Dataset generated in {time.perf_counter() - t0:.2f}s.")
    print(f"  Train: X={X_train.shape}, y={y_train.shape}")
    print(f"  Test:  X={X_test.shape}, y={y_test.shape}")
    
    class_names = ["Continuous", "Bimodal", "Mixed", "Binary Clutter"]
    
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_split=4, random_state=42),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_depth=8, random_state=42),
        "MLP Classifier": Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, alpha=1e-4, random_state=42))
        ]),
        "Support Vector Machine": Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", C=5.0, probability=True, random_state=42))
        ])
    }
    
    results = []
    best_model_name = None
    best_f1 = -1.0
    best_model_obj = None
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    axes = axes.flatten()
    
    for idx, (name, model) in enumerate(models.items()):
        print(f"\n>>> Training {name}...")
        t_start = time.perf_counter()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - t_start
        
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average="macro")
        f1_weighted = f1_score(y_test, y_pred, average="weighted")
        
        try:
            y_proba = model.predict_proba(X_test)
            roc_auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")
        except Exception:
            roc_auc = 0.0
            
        cm = confusion_matrix(y_test, y_pred, labels=list(range(len(class_names))))
        cm_norm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-8) * 100.0
        
        print(f"  Accuracy: {acc*100:.2f}% | Macro F1: {f1_macro*100:.2f}% | Weighted F1: {f1_weighted*100:.2f}% | ROC-AUC: {roc_auc:.4f} | Train Time: {train_time:.2f}s")
        
        results.append({
            "model": name,
            "accuracy": acc,
            "macro_f1": f1_macro,
            "weighted_f1": f1_weighted,
            "roc_auc": roc_auc,
            "train_time_s": train_time
        })
        
        if f1_macro > best_f1:
            best_f1 = f1_macro
            best_model_name = name
            best_model_obj = model
            
        annot = np.empty_like(cm, dtype=object)
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                annot[r, c] = f"{cm[r, c]}\n({cm_norm[r, c]:.1f}%)"
                
        sns.heatmap(cm, annot=annot, fmt="", cmap="Blues", ax=axes[idx],
                    xticklabels=class_names, yticklabels=class_names, cbar=False)
        axes[idx].set_title(f"{name}\nAccuracy: {acc*100:.1f}% | Macro F1: {f1_macro*100:.1f}%", fontsize=12, fontweight="bold")
        axes[idx].set_xlabel("Predicted Class", fontsize=10)
        axes[idx].set_ylabel("True Class", fontsize=10)
        
    plt.tight_layout()
    cm_path = "confusion_matrix_classifier.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"\nMulti-model confusion matrix visualization saved to: {cm_path}")
    
    df_results = pd.DataFrame(results)
    metrics_path = "classification_metrics.csv"
    df_results.to_csv(metrics_path, index=False)
    print(f"Model comparison metrics saved to: {metrics_path}")
    
    checkpoint_path = "best_field_classifier.joblib"
    joblib.dump({
        "model_name": best_model_name,
        "model": best_model_obj,
        "class_names": class_names,
        "macro_f1": best_f1
    }, checkpoint_path)
    print(f"Best model ({best_model_name} with Macro F1: {best_f1*100:.2f}%) saved to: {checkpoint_path}")
    
    y_pred_best = best_model_obj.predict(X_test)
    print("\n" + "=" * 80)
    print(f"Detailed Classification Report ({best_model_name}):")
    print("-" * 80)
    print(classification_report(y_test, y_pred_best, target_names=class_names, digits=4))
    print("=" * 80)

if __name__ == "__main__":
    train_and_evaluate_classifiers()
