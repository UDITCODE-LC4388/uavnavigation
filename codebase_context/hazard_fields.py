import os
import glob
import numpy as np
from PIL import Image
from codebase_context.classifier import sarle_bimodality_coefficient

# Cache for real dataset file paths classified by kind
_DATASET_CACHE = {
    "continuous": [],
    "bimodal": [],
    "mixed": []
}
_CACHE_INITIALIZED = False

def _bfs_connected(grid, start, goal, threshold=0.85):
    """
    Verifies if a path exists from start to goal in the grid
    where cell hazard value is less than the threshold.
    """
    size = grid.shape[0]
    if grid[start[0], start[1]] >= threshold or grid[goal[0], goal[1]] >= threshold:
        return False
        
    queue = [start]
    visited = {start}
    
    # 8-connected neighbors
    nei = [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]
    
    while queue:
        curr = queue.pop(0)
        if curr == goal:
            return True
            
        for dy, dx in nei:
            ny, nx = curr[0] + dy, curr[1] + dx
            if 0 <= ny < size and 0 <= nx < size:
                if (ny, nx) not in visited and grid[ny, nx] < threshold:
                    visited.add((ny, nx))
                    queue.append((ny, nx))
                    
    return False

def _generate_synthetic_field(kind, size, rng):
    """Generates a synthetic grid of size x size matching the statistical kind."""
    grid = np.zeros((size, size))
    
    # Generate Gaussian hills
    num_hills = rng.integers(6, 12)
    for _ in range(num_hills):
        cy = rng.uniform(5, size - 5)
        cx = rng.uniform(5, size - 5)
        amp = rng.uniform(0.3, 0.9)
        sigma = rng.uniform(8.0, 18.0)
        
        y, x = np.ogrid[:size, :size]
        dist_sq = (y - cy)**2 + (x - cx)**2
        hill = amp * np.exp(-dist_sq / (2 * sigma**2))
        grid = np.maximum(grid, hill)
        
    if kind == "bimodal":
        # Apply a sharp threshold to make it bimodal (high vs low values)
        grid = np.where(grid > 0.4, rng.uniform(0.75, 0.95, size=grid.shape), rng.uniform(0.0, 0.15, size=grid.shape))
    elif kind == "mixed":
        # Blend smooth and sharp features
        mask = grid > 0.5
        grid = np.where(mask, rng.uniform(0.7, 0.9, size=grid.shape), grid * 0.8)
        
    # Smooth continuous is left as smooth Gaussian mixture
    grid = np.clip(grid, 0.0, 1.0)
    
    # Ensure start and goal are clear
    start = (5, 5)
    goal = (size - 6, size - 6)
    
    # Clear region around start and goal
    for r in range(size):
        for c in range(size):
            d_start = np.sqrt((r - start[0])**2 + (c - start[1])**2)
            d_goal = np.sqrt((r - goal[0])**2 + (c - goal[1])**2)
            if d_start < 4:
                grid[r, c] *= (d_start / 4.0)
            if d_goal < 4:
                grid[r, c] *= (d_goal / 4.0)
                
    return grid, start, goal

def initialize_dataset_cache():
    """Scans FlyAwareV2-R dataset and classifies depth maps into categories."""
    global _CACHE_INITIALIZED
    if _CACHE_INITIALIZED:
        return
        
    dataset_dir = "FlyAwareV2-R"
    if not os.path.exists(dataset_dir):
        print("Dataset directory not found. Using synthetic fallback.")
        return
        
    # Find all PNG files in depth folders
    depth_files = glob.glob(os.path.join(dataset_dir, "**", "depth", "*.png"), recursive=True)
    if not depth_files:
        # Check for jpeg or other folders
        depth_files = glob.glob(os.path.join(dataset_dir, "**", "*.png"), recursive=True)
        depth_files = [f for f in depth_files if "depth" in f]
        
    if not depth_files:
        print("No depth images found in dataset. Using synthetic fallback.")
        return
        
    print(f"Scanning, classifying and pre-loading valid depth images from {len(depth_files)} files...")
    
    start = (5, 5)
    goal = (80 - 6, 80 - 6)
    
    for f in depth_files:
        try:
            with Image.open(f) as img:
                img_gray = img.convert('L')
                img_resized = img_gray.resize((80, 80))
                grid = 1.0 - np.array(img_resized) / 255.0
                
            # Clear start and goal pixels
            grid[start[0], start[1]] = 0.0
            grid[goal[0], goal[1]] = 0.0
            
            # Verify connectivity before caching
            if not _bfs_connected(grid, start, goal):
                continue
                
            bc = sarle_bimodality_coefficient(grid)
            
            if bc < 0.90:
                _DATASET_CACHE["continuous"].append(grid)
            elif bc >= 0.94:
                _DATASET_CACHE["bimodal"].append(grid)
            else:
                _DATASET_CACHE["mixed"].append(grid)
        except Exception as e:
            continue
            
    print(f"Dataset scanned and cached: {len(_DATASET_CACHE['continuous'])} continuous, "
          f"{len(_DATASET_CACHE['bimodal'])} bimodal, "
          f"{len(_DATASET_CACHE['mixed'])} mixed.")
    _CACHE_INITIALIZED = True

def generate_valid_field(kind, size=80, rng=None):
    """
    Generates a valid grid matching the requested statistical kind.
    Loads from the real FlyAwareV2 dataset if available, otherwise falls back to synthetic.
    """
    if rng is None:
        rng = np.random.default_rng()
    elif isinstance(rng, int):
        rng = np.random.default_rng(rng)
        
    # Attempt to load from real dataset
    initialize_dataset_cache()
    
    candidates = _DATASET_CACHE.get(kind, [])
    if candidates:
        idx = rng.choice(len(candidates))
        return candidates[idx].copy(), (5, 5), (size - 6, size - 6)
                
    # Fallback to synthetic if dataset isn't loaded or candidate fails validation
    for attempt in range(100):
        grid, start, goal = _generate_synthetic_field(kind, size, rng)
        if _bfs_connected(grid, start, goal):
            return grid, start, goal
            
    # Absolute fallback
    grid = np.zeros((size, size))
    return grid, (5, 5), (size - 6, size - 6)
