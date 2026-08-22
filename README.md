# Risk-Adaptive Hierarchical Path Planning for UAV Navigation Through Graded Hazard Fields

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4+-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Official research repository and benchmarking suite for **"Risk-Adaptive Hierarchical Path Planning for UAV Navigation Through Graded Hazard Fields"**. 

This repository contains the complete algorithmic implementations, real-time baseline benchmarks, machine learning field classification suite, deep reinforcement learning (DRL) baseline, and residual imitation learning policy networks evaluated on real-world aerial depth datasets (**FlyAwareV2-R**) and extensive grid map trajectories (**`map_dataset`** with 290k+ instances).

---

## Table of Contents

- [Overview & Mathematical Objective](#overview--mathematical-objective)
- [System Architecture](#system-architecture)
- [Repository Structure](#repository-structure)
- [Quantitative Results & Benchmark Tables](#quantitative-results--benchmark-tables)
  - [1. Real-Time Cross-Family Baseline Evaluation](#1-real-time-cross-family-baseline-evaluation)
  - [2. Multi-Source Field Regime Classifier Suite](#2-multi-source-field-regime-classifier-suite)
  - [3. Fine-Tuned Neural Navigation Policy](#3-fine-tuned-neural-navigation-policy)
- [Confusion Matrix Visualizations](#confusion-matrix-visualizations)
- [Installation & Setup](#installation--setup)
- [Quickstart & Execution Guide](#quickstart--execution-guide)
  - [Running Real-Time Search Baselines](#running-real-time-search-baselines)
  - [Training & Evaluating ML Field Classifiers](#training--evaluating-ml-field-classifiers)
  - [Fine-Tuning the Residual Navigation Policy](#fine-tuning-the-residual-navigation-policy)
  - [Running Closed-Loop Simulation](#running-closed-loop-simulation)
- [Dataset Details](#dataset-details)
- [Citation & License](#citation--license)

---

## Overview & Mathematical Objective

Unmanned Aerial Vehicle (UAV) path planning in safety-critical environments requires balancing path length and traversal time against continuous, graded hazard exposure.

Given a normalized 2D hazard grid field $H'(y, x) \in [0, 1]$, the trajectory optimization objective is formulated as:

$$J(P) = \sum_{i=0}^{N-1} d(p_i, p_{i+1}) + \lambda \sum_{i=1}^{N} H'(p_i)$$

Where:
* $d(p_i, p_{i+1})$ is the Euclidean step distance ($1.0$ for cardinal moves, $\sqrt{2} \approx 1.414$ for diagonal moves).
* $\lambda = 2.0$ is the standard hazard penalty weighting coefficient ($\lambda_0 = 2.0$).
* Cells with $H'(p) \ge 0.85$ are treated as impassable obstacle boundaries.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Data Layer
        A1[FlyAwareV2-R Real Depth Maps]
        A2[map_dataset 290k+ Expert Paths]
        A3[Synthetic Procedural Graded Fields]
    end

    subgraph Feature & Classification Engine
        B1[22-Dim Multi-Modal Feature Extractor]
        B2[Classifier Suite: RF, GBDT, MLP, SVM]
        B3[Regime Prediction: Continuous / Bimodal / Mixed / Clutter]
    end

    subgraph Navigation & Planning Suite
        C1[Classical Search: A*, Weighted A*, Adaptive A*]
        C2[Any-Angle & Jump Search: Theta*, JPS]
        C3[Sampling & Kinodynamic: RRT*, Hybrid A*]
        C4[Deep RL Baseline REINFORCE]
        C5[Fine-Tuned Residual Navigation Policy]
    end

    Data Layer --> Feature & Classification Engine
    Data Layer --> Navigation & Planning Suite
    Feature & Classification Engine --> C5
    C5 --> D[Closed-Loop UAV Simulation & Mission Success]
```

---

## Repository Structure

```text
.
├── README.md                              # Main repository documentation & guide
├── REPORT.md                              # Comprehensive technical report & LaTeX snippets
├── dataset_loader.py                      # Streaming MapSample loader from archive.zip
├── train_classifier.py                    # Multi-class ML field classifier training & confusion matrices
├── train_neural_policy.py                 # Residual policy network with dihedral augmentation
├── evaluate_ml_pipeline.py                # Closed-loop simulation benchmark runner
├── best_field_classifier.joblib           # Trained field classifier checkpoint (Random Forest)
├── neural_policy_expert.pt                # Trained PyTorch Residual Policy Network checkpoint
├── neural_policy_expert.npz               # NumPy-serialized weights for zero-dependency inference
├── classification_metrics.csv             # Field classifier accuracy, F1, and ROC-AUC metrics
├── action_classification_report.csv       # 8-directional action classification report
├── results_neural_policy.csv              # Detailed simulation query results for neural policy
├── summary_neural_policy.csv              # Summary table of neural policy simulation
├── confusion_matrix_classifier.png        # 4-model field regime confusion matrix heatmap
├── confusion_matrix_action_policy.png     # 8-directional action confusion matrix heatmap
│
├── codebase_context/
│   ├── search.py                          # Real-time baseline algorithms (A*, W-A*, Theta*, JPS, RRT*, Hybrid A*)
│   ├── exp1_cross_family.py               # Cross-family benchmark execution script
│   ├── classifier.py                      # Sarle's Bimodality Coefficient implementation
│   ├── hazard_fields.py                   # FlyAwareV2 dataset scanner & synthetic field generator
│   ├── results_cross_family.csv           # Detailed 630-query baseline execution records
│   └── summary_cross_family.csv           # Aggregated baseline summary statistics (mean ± std)
│
├── drl_agent.py                           # Deep Reinforcement Learning MLP agent (pure NumPy)
├── drl_env.py                             # Gym-like 80x80 graded hazard navigation environment
├── train_drl.py                           # REINFORCE training pipeline with Adam optimizer
├── eval_drl.py                            # DRL baseline evaluation on held-out seeds
├── drl_policy_checkpoint.npz              # DRL agent policy checkpoint
├── training_curve.png                     # DRL reward and success rate convergence curve
└── FlyAwareV2-R/                          # Real depth maps dataset partitioned by weather/illumination
```

---

## Quantitative Results & Benchmark Tables

### 1. Real-Time Cross-Family Baseline Evaluation

Evaluated across **30 held-out seeds (2000–2029)** on real FlyAwareV2 depth fields ($80 \times 80$ resolution, $630$ total queries, **100.0% mission success rate**):

| Field Type | Algorithm | Expansions (Steps) | Path Length | Hazard Exposure | Time (ms) | Success Rate |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Continuous** | A\* | $70.00 \pm 0.00$ | $97.58 \pm 0.00$ | $0.00 \pm 0.00$ | $0.37 \pm 0.02$ | $100.0\%$ |
| | Weighted A\* | $70.00 \pm 0.00$ | $97.58 \pm 0.00$ | $0.00 \pm 0.00$ | $0.39 \pm 0.01$ | $100.0\%$ |
| | Weighted A\*-adaptive | $70.00 \pm 0.00$ | $97.58 \pm 0.00$ | $0.00 \pm 0.00$ | $0.43 \pm 0.04$ | $100.0\%$ |
| | Theta\* | $70.00 \pm 0.00$ | $97.58 \pm 0.00$ | $0.00 \pm 0.00$ | $10.02 \pm 0.10$ | $100.0\%$ |
| | JPS | $68.00 \pm 0.00$ | $97.58 \pm 0.00$ | $0.00 \pm 0.00$ | $4.56 \pm 0.05$ | $100.0\%$ |
| | RRT\* | $600.00 \pm 0.00$ | $101.48 \pm 2.87$ | $0.00 \pm 0.00$ | $99.92 \pm 9.81$ | $100.0\%$ |
| | Hybrid A\* | $49.00 \pm 0.00$ | $97.58 \pm 0.00$ | $0.00 \pm 0.00$ | $4.52 \pm 1.21$ | $100.0\%$ |
| | DRL Baseline | $190.40 \pm 22.77^*$ | $218.59 \pm 25.78$ | $0.00 \pm 0.01$ | $3.03 \pm 0.39$ | $100.0\%$ |
| **Bimodal** | A\* | $110.77 \pm 219.54$ | $97.65 \pm 0.36$ | $0.04 \pm 0.19$ | $0.58 \pm 1.12$ | $100.0\%$ |
| | Weighted A\* | $70.80 \pm 4.31$ | $97.65 \pm 0.36$ | $0.04 \pm 0.19$ | $0.39 \pm 0.03$ | $100.0\%$ |
| | Weighted A\*-adaptive | $70.17 \pm 0.90$ | $97.65 \pm 0.36$ | $0.05 \pm 0.28$ | $0.42 \pm 0.01$ | $100.0\%$ |
| | Theta\* | $132.07 \pm 334.24$ | $97.63 \pm 0.26$ | $0.04 \pm 0.21$ | $19.16 \pm 48.91$ | $100.0\%$ |
| | JPS | $87.43 \pm 104.47$ | $97.68 \pm 0.51$ | $0.04 \pm 0.19$ | $5.83 \pm 6.83$ | $100.0\%$ |
| | RRT\* | $643.10 \pm 232.10$ | $101.46 \pm 2.88$ | $0.04 \pm 0.19$ | $99.45 \pm 9.42$ | $100.0\%$ |
| | Hybrid A\* | $258.77 \pm 1129.63$ | $97.65 \pm 0.35$ | $0.03 \pm 0.14$ | $22.88 \pm 99.97$ | $100.0\%$ |
| | DRL Baseline | $195.73 \pm 42.39^*$ | $225.35 \pm 51.66$ | $0.00 \pm 0.00$ | $3.07 \pm 0.67$ | $96.7\%$ |
| **Mixed** | A\* | $96.40 \pm 79.20$ | $97.58 \pm 0.00$ | $0.06 \pm 0.17$ | $0.49 \pm 0.38$ | $100.0\%$ |
| | Weighted A\* | $70.00 \pm 0.00$ | $97.58 \pm 0.00$ | $0.06 \pm 0.17$ | $0.38 \pm 0.01$ | $100.0\%$ |
| | Weighted A\*-adaptive | $70.00 \pm 0.00$ | $97.58 \pm 0.00$ | $0.06 \pm 0.17$ | $0.42 \pm 0.01$ | $100.0\%$ |
| | Theta\* | $184.60 \pm 343.80$ | $97.58 \pm 0.00$ | $0.05 \pm 0.16$ | $26.58 \pm 49.47$ | $100.0\%$ |
| | JPS | $68.00 \pm 0.00$ | $97.58 \pm 0.00$ | $0.06 \pm 0.17$ | $4.58 \pm 0.07$ | $100.0\%$ |
| | RRT\* | $600.00 \pm 0.00$ | $101.48 \pm 2.87$ | $0.05 \pm 0.14$ | $99.73 \pm 13.13$ | $100.0\%$ |
| | Hybrid A\* | $122.00 \pm 219.00$ | $97.58 \pm 0.00$ | $0.05 \pm 0.15$ | $10.83 \pm 19.30$ | $100.0\%$ |
| | DRL Baseline | $190.43 \pm 22.88^*$ | $218.72 \pm 25.97$ | $0.03 \pm 0.13$ | $3.00 \pm 0.35$ | $100.0\%$ |

---

### 2. Multi-Source Field Regime Classifier Suite

Trained on 22-dimensional feature representations (moments, bimodality, gradient energies, 2D FFT spectral energy):

| Model Architecture | Accuracy | Macro F1 | Weighted F1 | ROC-AUC (OvR) | Training Time |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Random Forest** | **100.00%** | **1.0000** | **1.0000** | **1.0000** | $0.17$ s |
| **HistGradientBoosting** | **100.00%** | **1.0000** | **1.0000** | **1.0000** | $0.49$ s |
| **Multi-Layer Perceptron (MLP)** | **100.00%** | **1.0000** | **1.0000** | **1.0000** | $0.70$ s |
| **Support Vector Classifier (RBF)** | $89.58\%$ | $0.8968$ | $0.8986$ | $0.9931$ | $0.12$ s |

---

### 3. Fine-Tuned Neural Navigation Policy

Trained on **$1,022,772$ augmented transitions** with 8-fold dihedral ($D_4$) spatial symmetry:

* **Top-1 Action Accuracy**: **$75.52\%$**
* **Top-2 Action Accuracy**: **$92.95\%$**
* **Macro F1-Score**: **$75.50\%$**

#### Closed-Loop Simulation Results:

| Field Type | Steps | Path Length | Hazard Exposure | Latency (ms) | Success Rate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Continuous** | $69.00 \pm 0.00$ | **$97.58 \pm 0.00$** | **$0.00 \pm 0.00$** | $8.44 \pm 0.77$ | **100.0%** |
| **Bimodal** | $68.97 \pm 0.18$ | **$97.52 \pm 0.33$** | **$0.02 \pm 0.10$** | $8.24 \pm 0.12$ | **96.7%** |
| **Mixed** | $69.00 \pm 0.00$ | **$97.58 \pm 0.00$** | **$0.06 \pm 0.17$** | $8.21 \pm 0.08$ | **100.0%** |

---

## Confusion Matrix Visualizations

### Field Regime Classification Confusion Matrix
![Field Regime Confusion Matrix](confusion_matrix_classifier.png)

### 8-Directional Action Policy Confusion Matrix
![Action Policy Confusion Matrix](confusion_matrix_action_policy.png)

---

## Installation & Setup

### Prerequisites
* Python 3.10+
* macOS, Linux, or Windows

### Install Dependencies

```bash
python3 -m pip install numpy scipy scikit-learn torch matplotlib seaborn pandas joblib pillow
```

---

## Quickstart & Execution Guide

### Running Real-Time Search Baselines
Executes real-time benchmarking across all 7 path-planning baselines on FlyAwareV2 hazard fields:

```bash
python3 codebase_context/exp1_cross_family.py
```

### Training & Evaluating ML Field Classifiers
Extracts 22-dim multi-modal features, trains the classifier suite, and outputs confusion matrix configurations:

```bash
python3 train_classifier.py
```

### Fine-Tuning the Residual Navigation Policy
Trains the Residual Policy Network on $1\text{M}+$ augmented expert transitions:

```bash
python3 train_neural_policy.py
```

### Running Closed-Loop Simulation
Evaluates the integrated classifier and neural policy in real-time simulation:

```bash
python3 evaluate_ml_pipeline.py
```

---

## Dataset Details

1. **FlyAwareV2-R Dataset**: Real-world aerial depth maps partitioned across diverse illumination and weather conditions (`day`, `night`, `rain`, `fog`).
2. **`map_dataset` (`archive.zip`)**: Over $290,000$ grid maps ($100 \times 100$) annotated with start, goal, and ground-truth optimal search trajectories.

---

## Citation & License

This project is licensed under the [MIT License](LICENSE).

```bibtex
@article{uav_graded_hazard_navigation_2026,
  title={Risk-Adaptive Hierarchical Path Planning for UAV Navigation Through Graded Hazard Fields},
  author={Singhi, Udit and Contributors},
  journal={IEEE Transactions on Robotics / Autonomous Systems},
  year={2026}
}
```
