import time
import numpy as np
import matplotlib.pyplot as plt
from drl_env import HazardGridEnv
from drl_agent import MLPPolicy

def train(episodes=2000, seed=42):
    print(f"Starting DRL agent training for {episodes} episodes with seed={seed}...")
    
    # Set seed for reproducibility
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    
    # Initialize environment and agent
    env = HazardGridEnv(size=80, lambda_reward=2.0)
    agent = MLPPolicy(input_dim=30, hidden_dim=32, output_dim=8, lr=0.005, beta_entropy=0.01)
    
    # Tracking metrics
    raw_returns = []
    moving_avg_returns = []
    successes = []
    moving_avg_success = []
    
    best_success_rate = -1.0
    checkpoint_path = "drl_policy_checkpoint.npz"
    
    field_types = ["continuous", "bimodal", "mixed"]
    start_time = time.time()
    
    for ep in range(1, episodes + 1):
        # Cycle field types
        kind = field_types[ep % 3]
        
        # Reset environment with seed
        # We can seed the environment generator using the episode number to ensure diversity
        state = env.reset(kind=kind, rng=rng)
        
        trajectory = []
        done = False
        ep_return = 0.0
        
        while not done:
            action, probs = agent.select_action(state, rng=rng)
            next_state, reward, done, info = env.step(action)
            
            trajectory.append({
                'state': state,
                'action': action,
                'reward': reward,
                'probs': probs
            })
            
            state = next_state
            ep_return += reward
            
        # Update policy weights at the end of the episode
        agent.update(trajectory)
        
        # Log metrics
        raw_returns.append(ep_return)
        success = info.get("success", False)
        successes.append(1.0 if success else 0.0)
        
        # Compute moving averages (window size 50)
        window = 50
        mv_ret = np.mean(raw_returns[-window:])
        mv_succ = np.mean(successes[-window:])
        moving_avg_returns.append(mv_ret)
        moving_avg_success.append(mv_succ)
        
        # Save checkpoint if it's the best policy seen so far
        if ep >= 100 and mv_succ >= best_success_rate:
            best_success_rate = mv_succ
            agent.save(checkpoint_path)
        
        if ep % 100 == 0 or ep == 1:
            elapsed = time.time() - start_time
            print(f"Episode {ep}/{episodes} | Return: {ep_return:.2f} (MA: {mv_ret:.2f}) | "
                  f"Success: {success} (MA: {mv_succ*100:.1f}%) | Time: {elapsed:.1f}s")
                  
    total_time = time.time() - start_time
    print(f"Training completed in {total_time:.1f} seconds.")
    
    print(f"Best success rate achieved during training: {best_success_rate*100:.1f}%")
    print(f"Peak policy checkpoint is saved to {checkpoint_path}")
    
    # Generate and save convergence plot
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.plot(raw_returns, label="Raw Episode Return", alpha=0.3, color="blue")
    plt.plot(moving_avg_returns, label="Moving Average (50 ep)", color="blue", linewidth=2)
    plt.title("Training Episode Returns")
    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.grid(True)
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(successes, label="Raw Success", alpha=0.1, color="green")
    plt.plot(moving_avg_success, label="Moving Average (50 ep)", color="green", linewidth=2)
    plt.title("Training Success Rate")
    plt.xlabel("Episode")
    plt.ylabel("Success Rate")
    plt.ylim(-0.05, 1.05)
    plt.grid(True)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig("training_curve.png", dpi=150)
    plt.close()
    print("Convergence plot saved to training_curve.png")

if __name__ == '__main__':
    train(episodes=2000)
