import io
import math
import sys
import types
import zipfile
import numpy as np
import torch
from codebase_context import search

# Register dynamic stub for dataset.map_sample.MapSample for pickle compatibility
dataset_mod = types.ModuleType("dataset")
map_sample_mod = types.ModuleType("dataset.map_sample")

class MapSample:
    def __init__(self, *args, **kwargs):
        pass
    def __setstate__(self, state):
        self.__dict__.update(state)

map_sample_mod.MapSample = MapSample
dataset_mod.map_sample = map_sample_mod
sys.modules["dataset"] = dataset_mod
sys.modules["dataset.map_sample"] = map_sample_mod

class MapDatasetLoader:
    """
    High-performance streaming dataset loader that reads MapSample instances
    directly from archive.zip without extracting all files to disk.
    """
    def __init__(self, zip_path="archive.zip"):
        self.zip_path = zip_path
        self._zf = None
        self._all_files = []
        self.train_files = []
        self.val_files = []
        self.test_files = []
        self._init_index()
        
    def _init_index(self):
        with zipfile.ZipFile(self.zip_path, "r") as zf:
            namelist = zf.namelist()
            self._all_files = [n for n in namelist if n.endswith(".pt")]
            self.train_files = [n for n in self._all_files if "map_dataset/train" in n]
            self.val_files = [n for n in self._all_files if "map_dataset/validation" in n]
            self.test_files = [n for n in self._all_files if "map_dataset/test" in n]
            
        print(f"MapDatasetLoader indexed {len(self._all_files)} samples:")
        print(f"  Train: {len(self.train_files)} | Val: {len(self.val_files)} | Test: {len(self.test_files)}")
        
    def get_sample_by_name(self, file_name):
        with zipfile.ZipFile(self.zip_path, "r") as zf:
            data = zf.read(file_name)
            obj = torch.load(io.BytesIO(data), weights_only=False)
            
            # Extract attributes
            grid = obj.map.cpu().numpy().astype(np.float32)
            start = tuple(obj.start.cpu().numpy().astype(int))
            goal = tuple(obj.goal.cpu().numpy().astype(int))
            path = obj.path.cpu().numpy().astype(int)
            return grid, start, goal, path
            
    def load_split_samples(self, split="train", max_samples=1000, rng=None):
        """
        Loads up to max_samples from the requested split ('train', 'val', or 'test').
        Returns list of dicts: {'grid': np.ndarray, 'start': (y,x), 'goal': (y,x), 'path': np.ndarray}
        """
        if rng is None:
            rng = np.random.default_rng(42)
        elif isinstance(rng, int):
            rng = np.random.default_rng(rng)
            
        if split == "train":
            file_pool = self.train_files
        elif split == "val":
            file_pool = self.val_files
        else:
            file_pool = self.test_files
            
        n_to_pick = min(len(file_pool), max_samples)
        selected_files = rng.choice(file_pool, size=n_to_pick, replace=False)
        
        samples = []
        with zipfile.ZipFile(self.zip_path, "r") as zf:
            for f in selected_files:
                try:
                    data = zf.read(f)
                    obj = torch.load(io.BytesIO(data), weights_only=False)
                    grid = obj.map.cpu().numpy().astype(np.float32)
                    start = tuple(obj.start.cpu().numpy().astype(int))
                    goal = tuple(obj.goal.cpu().numpy().astype(int))
                    path = obj.path.cpu().numpy().astype(int)
                    samples.append({
                        "file": f,
                        "grid": grid,
                        "start": start,
                        "goal": goal,
                        "path": path
                    })
                except Exception as e:
                    continue
                    
        return samples

def extract_state_observation(grid, current_pos, goal, patch_size=5):
    """
    Extracts a 30-dimensional observation vector matching the DRL / navigation environment:
    - Normalized position: (y/size, x/size) [2 dims]
    - Local 5x5 hazard patch [25 dims]
    - Normalized direction-to-goal unit vector [2 dims]
    - Normalized distance-to-goal [1 dim]
    """
    size_y, size_x = grid.shape
    y, x = current_pos
    
    # 1. Normalized position
    pos_norm = np.array([y / size_y, x / size_x], dtype=np.float32)
    
    # 2. Local 5x5 patch
    half_p = patch_size // 2
    patch = np.zeros((patch_size, patch_size), dtype=np.float32)
    for r_idx, r in enumerate(range(y - half_p, y + half_p + 1)):
        for c_idx, c in enumerate(range(x - half_p, x + half_p + 1)):
            if 0 <= r < size_y and 0 <= c < size_x:
                patch[r_idx, c_idx] = grid[r, c]
            else:
                patch[r_idx, c_idx] = 1.0  # Treat boundaries as obstacles
    patch_flat = patch.flatten()
    
    # 3. Direction and distance to goal
    dy = goal[0] - y
    dx = goal[1] - x
    goal_dist = math.hypot(dy, dx)
    max_dist = math.hypot(size_y, size_x)
    
    if goal_dist > 0:
        dir_norm = np.array([dy / goal_dist, dx / goal_dist], dtype=np.float32)
    else:
        dir_norm = np.array([0.0, 0.0], dtype=np.float32)
        
    dist_norm = np.array([goal_dist / max_dist], dtype=np.float32)
    
    obs = np.concatenate([pos_norm, patch_flat, dir_norm, dist_norm])
    return obs

def extract_trajectory_transitions(sample):
    """
    Extracts step-by-step (obs_t, action_t) transitions from an expert trajectory.
    Matches action to index in NEI8 [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)].
    """
    grid = sample["grid"]
    goal = sample["goal"]
    path = sample["path"]
    
    # Pre-map (dy, dx) to NEI8 action index
    offset_to_act = {offset: idx for idx, offset in enumerate(search.NEI8)}
    
    observations = []
    actions = []
    
    for t in range(len(path) - 1):
        curr_p = (int(path[t][0]), int(path[t][1]))
        next_p = (int(path[t+1][0]), int(path[t+1][1]))
        
        dy = next_p[0] - curr_p[0]
        dx = next_p[1] - curr_p[1]
        
        # Clamp dy, dx to {-1, 0, 1} if steps are larger
        sign_dy = 1 if dy > 0 else (-1 if dy < 0 else 0)
        sign_dx = 1 if dx > 0 else (-1 if dx < 0 else 0)
        
        offset = (sign_dy, sign_dx)
        if offset in offset_to_act:
            act = offset_to_act[offset]
            obs = extract_state_observation(grid, curr_p, goal)
            observations.append(obs)
            actions.append(act)
            
    return observations, actions
