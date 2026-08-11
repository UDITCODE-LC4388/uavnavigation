import numpy as np

class AdamOptimizer:
    """NumPy implementation of the Adam Optimizer."""
    def __init__(self, lr=0.005, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = {}
        self.v = {}
        
    def step(self, params, grads):
        self.t += 1
        for key in params.keys():
            if key not in self.m:
                self.m[key] = np.zeros_like(params[key])
                self.v[key] = np.zeros_like(params[key])
                
            # Update biased first moment estimate
            self.m[key] = self.beta1 * self.m[key] + (1.0 - self.beta1) * grads[key]
            # Update biased second raw moment estimate
            self.v[key] = self.beta2 * self.v[key] + (1.0 - self.beta2) * (grads[key] ** 2)
            
            # Compute bias-corrected first moment estimate
            m_hat = self.m[key] / (1.0 - self.beta1 ** self.t)
            # Compute bias-corrected second raw moment estimate
            v_hat = self.v[key] / (1.0 - self.beta2 ** self.t)
            
            # Update parameters
            params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

class MLPPolicy:
    """A 2-hidden layer MLP policy network implemented in NumPy."""
    def __init__(self, input_dim=30, hidden_dim=32, output_dim=8, lr=0.002, beta_entropy=0.01):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.beta_entropy = beta_entropy
        
        # Xavier/Glorot Initialization
        self.params = {
            'W1': np.random.normal(0.0, np.sqrt(2.0 / (input_dim + hidden_dim)), (input_dim, hidden_dim)),
            'b1': np.zeros(hidden_dim),
            'W2': np.random.normal(0.0, np.sqrt(2.0 / (hidden_dim + hidden_dim)), (hidden_dim, hidden_dim)),
            'b2': np.zeros(hidden_dim),
            'W3': np.random.normal(0.0, np.sqrt(2.0 / (hidden_dim + output_dim)), (hidden_dim, output_dim)),
            'b3': np.zeros(output_dim)
        }
        
        self.optimizer = AdamOptimizer(lr=lr)
        
    def _softmax(self, x):
        # Shift input for numerical stability
        exp_x = np.exp(x - np.max(x))
        return exp_x / np.sum(exp_x)
        
    def forward(self, state):
        """Forward pass. Returns action probabilities and hidden activations."""
        z1 = np.dot(state, self.params['W1']) + self.params['b1']
        h1 = np.tanh(z1)
        
        z2 = np.dot(h1, self.params['W2']) + self.params['b2']
        h2 = np.tanh(z2)
        
        z3 = np.dot(h2, self.params['W3']) + self.params['b3']
        probs = self._softmax(z3)
        
        return probs, h1, h2
        
    def select_action(self, state, rng=None):
        """Samples an action from the policy's probability distribution."""
        probs, _, _ = self.forward(state)
        # Handle rounding errors to ensure probabilities sum to 1.0
        probs = probs / np.sum(probs)
        
        if rng is None:
            return np.random.choice(self.output_dim, p=probs), probs
        else:
            return rng.choice(self.output_dim, p=probs), probs
            
    def update(self, trajectory):
        """
        Updates the policy using REINFORCE algorithm based on a single episode trajectory.
        trajectory: list of dicts with keys 'state', 'action', 'reward', 'probs'
        """
        states = [step['state'] for step in trajectory]
        actions = [step['action'] for step in trajectory]
        rewards = [step['reward'] for step in trajectory]
        
        # 1. Compute discounted returns G_t
        T = len(trajectory)
        gamma = 0.99
        returns = np.zeros(T)
        g = 0.0
        for t in reversed(range(T)):
            g = rewards[t] + gamma * g
            returns[t] = g
            
        # 2. Standardize returns to reduce variance
        if T > 1:
            mean_ret = np.mean(returns)
            std_ret = np.std(returns)
            if std_ret > 1e-8:
                returns = (returns - mean_ret) / std_ret
                
        # 3. Accumulate gradients over the trajectory
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        
        for t in range(T):
            x = states[t]
            a = actions[t]
            G = returns[t]
            
            # Re-run forward pass to get activations for this step
            probs, h1, h2 = self.forward(x)
            
            # Policy gradient loss term: dLoss/dLogit = (p - e_a) * G
            d_z3 = probs.copy()
            d_z3[a] -= 1.0
            d_z3 = d_z3 * G
            
            # Add entropy regularization gradient
            # Entropy H = - sum p_i log p_i
            # d(-H)/dz_i = p_i (log p_i + H)
            # We want to maximize H (minimize -H), so we add this term
            entropy = -np.sum(probs * np.log(probs + 1e-15))
            d_entropy = probs * (np.log(probs + 1e-15) + entropy)
            d_z3 += self.beta_entropy * d_entropy
            
            # Output Layer Gradients
            grads['W3'] += np.outer(h2, d_z3)
            grads['b3'] += d_z3
            
            # Backpropagation to Hidden Layer 2
            d_h2 = np.dot(self.params['W3'], d_z3)
            d_z2 = d_h2 * (1.0 - h2 ** 2)  # Derivative of tanh
            
            grads['W2'] += np.outer(h1, d_z2)
            grads['b2'] += d_z2
            
            # Backpropagation to Hidden Layer 1
            d_h1 = np.dot(self.params['W2'], d_z2)
            d_z1 = d_h1 * (1.0 - h1 ** 2)
            
            grads['W1'] += np.outer(x, d_z1)
            grads['b1'] += d_z1
            
        # 4. Normalize and clip gradients by episode length to prevent collapse
        for k in grads.keys():
            grads[k] /= T
            grads[k] = np.clip(grads[k], -2.0, 2.0)
            
        # 5. Apply parameter updates
        self.optimizer.step(self.params, grads)
        
    def save(self, filepath):
        """Saves weights and biases to a .npz file."""
        np.savez(filepath, **self.params)
        
    def load(self, filepath):
        """Loads weights and biases from a .npz file."""
        data = np.load(filepath)
        for k in self.params.keys():
            self.params[k] = data[k]
