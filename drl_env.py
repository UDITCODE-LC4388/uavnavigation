import numpy as np
from codebase_context import hazard_fields
from codebase_context import search

class HazardGridEnv:
    """
    A custom Gym-like environment for path planning on an 80x80 hazard grid.
    The agent moves in 8-connected grid directions and receives step-by-step
    rewards corresponding to the optimization objective:
    r_t = - distance_stepped - lambda_reward * H'(cell)
    """
    def __init__(self, size=80, lambda_reward=2.0, goal_bonus=100.0, step_limit_factor=4.0):
        self.size = size
        self.lambda_reward = lambda_reward
        self.goal_bonus = goal_bonus
        self.step_limit_factor = step_limit_factor
        
        self.grid = None
        self.start = None
        self.goal = None
        self.current_pos = None
        self.steps = 0
        self.max_steps = 0
        self.path = []
        
    def reset(self, kind="continuous", rng=None):
        """Resets the environment with a fresh grid of the specified kind."""
        self.grid, self.start, self.goal = hazard_fields.generate_valid_field(kind, self.size, rng)
        self.current_pos = self.start
        self.steps = 0
        
        # Max steps is 4x the Euclidean distance from start to goal
        start_goal_dist = search.dist(self.start, self.goal)
        self.max_steps = int(self.step_limit_factor * start_goal_dist)
        
        self.path = [self.current_pos]
        return self._get_obs()
        
    def _get_obs(self):
        """
        Returns a 30-dimensional observation vector:
        - Normalized current position: (y/size, x/size) [2 values]
        - 5x5 local patch of hazard values centered on the agent (zero-padded) [25 values]
        - Normalized direction-to-goal vector [2 values]
        - Normalized distance-to-goal: dist / max_dist [1 value]
        """
        y, x = self.current_pos
        
        # 1. Normalized position (2 dims)
        pos_norm = np.array([y / self.size, x / self.size], dtype=np.float32)
        
        # 2. Local 5x5 patch (25 dims)
        patch = np.zeros((5, 5), dtype=np.float32)
        for r_idx, r in enumerate(range(y - 2, y + 3)):
            for c_idx, c in enumerate(range(x - 2, x + 3)):
                if 0 <= r < self.size and 0 <= c < self.size:
                    patch[r_idx, c_idx] = self.grid[r, c]
                else:
                    patch[r_idx, c_idx] = 1.0  # Treat out of bounds as maximum hazard (obstacle)
        patch_flat = patch.flatten()
        
        # 3. Direction and distance to goal (3 dims)
        dy = self.goal[0] - y
        dx = self.goal[1] - x
        goal_dist = np.sqrt(dy**2 + dx**2)
        max_dist = np.sqrt(2) * self.size
        
        if goal_dist > 0:
            dir_norm = np.array([dy / goal_dist, dx / goal_dist], dtype=np.float32)
        else:
            dir_norm = np.array([0.0, 0.0], dtype=np.float32)
            
        dist_norm = np.array([goal_dist / max_dist], dtype=np.float32)
        
        # Concatenate into 30-dimensional vector
        obs = np.concatenate([pos_norm, patch_flat, dir_norm, dist_norm])
        return obs
        
    def step(self, action):
        """
        Executes one step in the environment.
        action: int from 0 to 7 corresponding to NEI8 index.
        """
        self.steps += 1
        
        # Get movement offset
        dy, dx = search.NEI8[action]
        step_dist = np.sqrt(dy**2 + dx**2)  # 1.0 for cardinal, 1.414 for diagonal
        
        next_y = self.current_pos[0] + dy
        next_x = self.current_pos[1] + dx
        
        # 1. Check out of bounds
        if not (0 <= next_y < self.size and 0 <= next_x < self.size):
            reward = -5.0
            done = False
            success = False
            return self._get_obs(), reward, done, {"success": success, "reason": "out_of_bounds"}
            
        self.current_pos = (next_y, next_x)
        self.path.append(self.current_pos)
        
        # 2. Check if goal reached
        if self.current_pos == self.goal:
            # Reached goal!
            reward = self.goal_bonus - step_dist - self.lambda_reward * self.grid[next_y, next_x]
            done = True
            success = True
            return self._get_obs(), reward, done, {"success": success, "reason": "goal_reached"}
            
        # 3. Check step limit
        if self.steps >= self.max_steps:
            reward = - step_dist - self.lambda_reward * self.grid[next_y, next_x]
            done = True
            success = False
            return self._get_obs(), reward, done, {"success": success, "reason": "step_limit_exceeded"}
            
        # 4. Standard step
        # Cost is distance + lambda * hazard_exposure
        reward = - step_dist - self.lambda_reward * self.grid[next_y, next_x]
        done = False
        success = False
        return self._get_obs(), reward, done, {"success": success}
