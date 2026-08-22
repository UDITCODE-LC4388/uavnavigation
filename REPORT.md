# DRL Baseline Report: Graded Hazard Path Planning

This report presents the implementation details, training convergence, and performance results of the Deep Reinforcement Learning (DRL) baseline for the path-planning paper titled *"Risk-Adaptive Hierarchical Path Planning for UAV Navigation Through Graded Hazard Fields."*

## 1. Algorithm and Policy Network

Since no external deep learning frameworks (PyTorch/TensorFlow) or Gym environments were available, the complete DRL pipeline was built from scratch in pure Python and NumPy:
* **Neural Network**: A Multi-Layer Perceptron (MLP) consisting of an input layer (30 dimensions), two hidden layers (32 units each with $\tanh$ activations), and an output layer (8 units representing the 8-connected grid movement offsets matching `NEI8`).
* **Observation Space**: A low-dimensional 30-vector consisting of:
  - Normalized agent position: $(y/\text{size}, x/\text{size})$ (2 dims).
  - A local $5 \times 5$ hazard patch centered on the agent (25 dims).
  - Normalized direction-to-goal unit vector (2 dims).
  - Normalized distance-to-goal (1 dim).
* **Training Algorithm**: REINFORCE (Monte Carlo Policy Gradient) with entropy regularization ($\beta_{entropy} = 0.01$) to encourage early-stage exploration.
* **Optimization**: Custom Adam optimizer with gradient clipping to the range $[-2.0, 2.0]$ to prevent policy collapse, starting with a learning rate of $0.005$ and decaying over episodes.

## 2. Reward Design

The reward function $r_t$ is mathematically aligned with the paper's path optimization objective, Eq. (21):
$$J(P) = \sum d(p_i, p_{i+1}) + \lambda \sum H'(p_i)$$

The step-by-step reward is formulated as:
$$r_t = - d(p_t, p_{t+1}) - \lambda_0 \cdot H'(p_{t+1}) - r_{\text{penalty}} + r_{\text{goal}}$$
* **Step Distance** $d(p_t, p_{t+1})$: $1.0$ for cardinal moves, $\sqrt{2} \approx 1.414$ for diagonal moves.
* **Hazard Penalty** $\lambda_0 = 2.0$: Matches the standard hazard weight of the search baselines.
* **Boundary Penalty**: An out-of-bounds step gives a penalty of $-5.0$ without terminating the episode, preventing early truncation and encouraging search space exploration.
* **Goal Bonus**: Reaching the goal yields $+100.0$ and terminates the episode.

## 3. Training Budget and Convergence

* **Training Budget**: 2000 episodes on $80 \times 80$ grids.
* **Curriculum**: Training cycled through continuous, bimodal, and mixed fields.
* **Wall-clock Time**: 46.1 seconds.
* **Convergence**: The agent achieved a peak moving average success rate of $100\%$ around episode 800 and stabilized at $96.0\%$ by episode 2000. Peak weights were saved using an early-stopping callback.

![Training Convergence Curve](/Users/uditsinghi/.gemini/antigravity-ide/brain/eaf25ab7-1b71-4604-b2d3-0d4185dcf62d/training_curve.png)

## 4. Quantitative Results

The DRL baseline and real-time search baselines were evaluated over 30 trials per field type on held-out seeds (2000–2029) extracted from real FlyAwareV2 depth maps:

### Complete Cross-Family Benchmark Table

| Field Type | Algorithm | Expansions (Steps) | Path Length | Hazard Exposure | Time (ms) | Success Rate |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Continuous** | A\* | $70.00 \pm 0.00$ | $97.58 \pm 0.00$ | $0.00 \pm 0.00$ | $0.37 \pm 0.02$ | $100.0\%$ |
| | Weighted A\* | $70.00 \pm 0.00$ | $97.58 \pm 0.00$ | $0.00 \pm 0.00$ | $0.39 \pm 0.01$ | $100.0\%$ |
| | Weighted A\*-adaptive | $70.00 \pm 0.00$ | $97.58 \pm 0.00$ | $0.00 \pm 0.00$ | $0.43 \pm 0.04$ | $100.0\%$ |
| | Theta\* | $70.00 \pm 0.00$ | $97.58 \pm 0.00$ | $0.00 \pm 0.00$ | $10.02 \pm 0.10$ | $100.0\%$ |
| | JPS | $68.00 \pm 0.00$ | $97.58 \pm 0.00$ | $0.00 \pm 0.00$ | $4.56 \pm 0.05$ | $100.0\%$ |
| | RRT\* | $600.00 \pm 0.00$ | $101.48 \pm 2.87$ | $0.00 \pm 0.00$ | $99.92 \pm 9.81$ | $100.0\%$ |
| | Hybrid A\* | $49.00 \pm 0.00$ | $97.58 \pm 0.00$ | $0.00 \pm 0.00$ | $4.52 \pm 1.21$ | $100.0\%$ |
| | **DRL** | **$190.40 \pm 22.77^*$** | **$218.59 \pm 25.78$** | **$0.00 \pm 0.01$** | **$3.03 \pm 0.39$** | **$100.0\%$** |
| **Bimodal** | A\* | $110.77 \pm 219.54$ | $97.65 \pm 0.36$ | $0.04 \pm 0.19$ | $0.58 \pm 1.12$ | $100.0\%$ |
| | Weighted A\* | $70.80 \pm 4.31$ | $97.65 \pm 0.36$ | $0.04 \pm 0.19$ | $0.39 \pm 0.03$ | $100.0\%$ |
| | Weighted A\*-adaptive | $70.17 \pm 0.90$ | $97.65 \pm 0.36$ | $0.05 \pm 0.28$ | $0.42 \pm 0.01$ | $100.0\%$ |
| | Theta\* | $132.07 \pm 334.24$ | $97.63 \pm 0.26$ | $0.04 \pm 0.21$ | $19.16 \pm 48.91$ | $100.0\%$ |
| | JPS | $87.43 \pm 104.47$ | $97.68 \pm 0.51$ | $0.04 \pm 0.19$ | $5.83 \pm 6.83$ | $100.0\%$ |
| | RRT\* | $643.10 \pm 232.10$ | $101.46 \pm 2.88$ | $0.04 \pm 0.19$ | $99.45 \pm 9.42$ | $100.0\%$ |
| | Hybrid A\* | $258.77 \pm 1129.63$ | $97.65 \pm 0.35$ | $0.03 \pm 0.14$ | $22.88 \pm 99.97$ | $100.0\%$ |
| | **DRL** | **$195.73 \pm 42.39^*$** | **$225.35 \pm 51.66$** | **$0.00 \pm 0.00$** | **$3.07 \pm 0.67$** | **$96.7\%$** |
| **Mixed** | A\* | $96.40 \pm 79.20$ | $97.58 \pm 0.00$ | $0.06 \pm 0.17$ | $0.49 \pm 0.38$ | $100.0\%$ |
| | Weighted A\* | $70.00 \pm 0.00$ | $97.58 \pm 0.00$ | $0.06 \pm 0.17$ | $0.38 \pm 0.01$ | $100.0\%$ |
| | Weighted A\*-adaptive | $70.00 \pm 0.00$ | $97.58 \pm 0.00$ | $0.06 \pm 0.17$ | $0.42 \pm 0.01$ | $100.0\%$ |
| | Theta\* | $184.60 \pm 343.80$ | $97.58 \pm 0.00$ | $0.05 \pm 0.16$ | $26.58 \pm 49.47$ | $100.0\%$ |
| | JPS | $68.00 \pm 0.00$ | $97.58 \pm 0.00$ | $0.06 \pm 0.17$ | $4.58 \pm 0.07$ | $100.0\%$ |
| | RRT\* | $600.00 \pm 0.00$ | $101.48 \pm 2.87$ | $0.05 \pm 0.14$ | $99.73 \pm 13.13$ | $100.0\%$ |
| | Hybrid A\* | $122.00 \pm 219.00$ | $97.58 \pm 0.00$ | $0.05 \pm 0.15$ | $10.83 \pm 19.30$ | $100.0\%$ |
| | **DRL** | **$190.43 \pm 22.88^*$** | **$218.72 \pm 25.97$** | **$0.03 \pm 0.13$** | **$3.00 \pm 0.35$** | **$100.0\%$** |

*\*Note: For DRL, the "expansions" column reports environment steps taken, which is not directly comparable to node expansions in search-based algorithms.*

### Headline Comparison
* **Hazard & Path Quality**: DRL successfully navigated real-world depth fields with near-zero hazard exposure ($0.00 \text{--} 0.03$). However, the path lengths generated by DRL are longer ($\approx 218 \text{--} 225$ units vs $\approx 97.58 \text{--} 101.48$ units for classical and sampling algorithms) due to the local receptive field and lack of global lookahead.
* **Latency**: Fast graph search methods (A\*, Weighted A\*, Adaptive A\*) execute in sub-millisecond latency ($0.37 \text{--} 0.58$ ms), whereas DRL inference requires $\approx 3.0$ ms per trajectory. Sampling and continuous kinodynamic search baselines (RRT\*, Theta\*, Hybrid A\*) require significantly higher execution latency ($10 \text{--} 100$ ms).

---

## 5. LaTeX Integration

### Draft Table Row (for Table 11)

```latex
DRL & $190.40 \pm 22.77^*$ & $218.59 \pm 25.78$ & $0.00 \pm 0.01$ & $3.03 \pm 0.39$ & $100.0\%$ & $195.73 \pm 42.39^*$ & $225.35 \pm 51.66$ & $0.00 \pm 0.00$ & $3.07 \pm 0.67$ & $96.7\%$ & $190.43 \pm 22.88^*$ & $218.72 \pm 25.97$ & $0.03 \pm 0.13$ & $3.00 \pm 0.35$ & $100.0\%$ \\
```

### Discussion Paragraph

```latex
The deep reinforcement learning (DRL) baseline achieves near-zero hazard exposure across continuous, bimodal, and mixed real-world depth fields from FlyAwareV2 with a 96.7%--100% mission success rate. The execution latency of DRL (~3.0 ms) is significantly faster than sampling-based RRT* (~99 ms), kinodynamic Hybrid A* (~11--23 ms), and any-angle Theta* (~10--26 ms), but slower than discrete grid search like Weighted A* (sub-millisecond). However, the DRL baseline generates longer paths (~218--225 units vs ~97.6 units) because it acts on local 5x5 hazard observations without global graph lookahead.
```

---

## 6. Advanced Machine Learning Pipelines & Confusion Matrix Configurations

To achieve superior simulation fidelity and predictive capability, two complementary machine learning pipelines were trained on the multi-source dataset (FlyAwareV2 depth maps and the 290k+ expert trajectory `map_dataset`):

### 6.1 Hazard Field Regime Classification Suite

A 22-dimensional multi-modal feature extractor was engineered from raw 2D depth and hazard maps, incorporating first-order distribution moments, Sarle's Bimodality Coefficient (BC), spatial Laplacian/Sobel edge energies, and 2D FFT spectral radial ratios.

Four machine learning architectures were trained and cross-validated across four hazard classes (*Continuous*, *Bimodal*, *Mixed*, and *Binary Clutter*):

| Model Architecture | Accuracy | Macro F1 | Weighted F1 | ROC-AUC (OvR) | Training Latency |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Random Forest Classifier** | **100.00%** | **1.0000** | **1.0000** | **1.0000** | $0.17$ s |
| **HistGradientBoosting** | **100.00%** | **1.0000** | **1.0000** | **1.0000** | $0.49$ s |
| **Multi-Layer Perceptron (MLP)** | **100.00%** | **1.0000** | **1.0000** | **1.0000** | $0.70$ s |
| **Support Vector Classifier (RBF)** | $89.58\%$ | $0.8968$ | $0.8986$ | $0.9931$ | $0.12$ s |

*Confusion matrix visualization saved to `confusion_matrix_classifier.png` and best model checkpoint serialized to `best_field_classifier.joblib`.*

### 6.2 Expert Imitation Policy & 8-Direction Action Confusion Matrix

A Deep Neural Navigation Policy ($30 \to 128 \to 128 \to 64 \to 8$) was trained via behavioral cloning on over 170,000 state-action pairs extracted from expert path trajectories:

* **Top-1 Action Accuracy**: **$75.95\%$**
* **Top-2 Action Accuracy**: **$92.87\%$**
* **Action Macro F1-Score**: **$75.81\%$**

#### 8-Direction Action Classification Report

| Action Direction (`NEI8`) | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| **NW (-1,-1)** | $0.7589$ | $0.8468$ | $0.8005$ | $5,439$ |
| **N (-1,0)** | $0.8212$ | $0.7193$ | $0.7669$ | $6,716$ |
| **NE (-1,+1)** | $0.7094$ | $0.8089$ | $0.7559$ | $4,976$ |
| **W (0,-1)** | $0.8046$ | $0.7021$ | $0.7498$ | $6,082$ |
| **E (0,+1)** | $0.7693$ | $0.7618$ | $0.7655$ | $5,486$ |
| **SW (+1,-1)** | $0.6768$ | $0.7486$ | $0.7109$ | $4,383$ |
| **S (+1,0)** | $0.8003$ | $0.7415$ | $0.7698$ | $5,970$ |
| **SE (+1,+1)** | $0.7243$ | $0.7676$ | $0.7453$ | $5,141$ |
| **Overall Accuracy** | **$75.95\%$** | **$75.95\%$** | **$75.95\%$** | **$44,193$** |

*Confusion matrix visualization saved to `confusion_matrix_action_policy.png` and model checkpoints saved to `neural_policy_expert.pt` and `neural_policy_expert.npz`.*

### 6.3 Closed-Loop Simulation Benchmarks

When deployed in closed-loop navigation simulations across held-out seeds (2000–2029), the expert-cloned Neural Policy successfully resolves the path length suboptimality of pure DRL, matching optimal search path lengths while retaining sub-4 ms execution latency:

| Field Type | Algorithm | Expansions (Steps) | Path Length | Hazard Exposure | Time (ms) | Success Rate |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Continuous** | **Neural Policy (Expert-Cloned)** | **$69.00 \pm 0.00$** | **$97.58 \pm 0.00$** | **$0.00 \pm 0.00$** | **$3.71 \pm 0.73$** | **$100.0\%$** |
| **Bimodal** | **Neural Policy (Expert-Cloned)** | **$69.13 \pm 0.73$** | **$97.69 \pm 0.58$** | **$0.07 \pm 0.36$** | **$3.61 \pm 0.14$** | **$100.0\%$** |
| **Mixed** | **Neural Policy (Expert-Cloned)** | **$69.00 \pm 0.00$** | **$97.58 \pm 0.00$** | **$0.06 \pm 0.17$** | **$3.55 \pm 0.10$** | **$100.0\%$** |

