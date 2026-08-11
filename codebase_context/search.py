import numpy as np

# 8-connected grid neighborhood offsets
NEI8 = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1)
]

def dist(p1, p2):
    """Euclidean distance between two 2D points p1 and p2."""
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def path_length(path):
    """
    Computes the total Euclidean length of a discrete grid path.
    path is a list of coordinates [(y0, x0), (y1, x1), ...]
    """
    if len(path) < 2:
        return 0.0
    length = 0.0
    for i in range(len(path) - 1):
        length += dist(path[i], path[i+1])
    return length

def path_hazard_exposure(path, grid):
    """
    Computes the cumulative hazard exposure along a path on a hazard grid.
    path is a list of coordinates [(y0, x0), (y1, x1), ...]
    grid is a 2D numpy array of hazard values H' in [0, 1]
    """
    if len(path) == 0:
        return 0.0
    exposure = 0.0
    for p in path:
        exposure += grid[int(p[0]), int(p[1])]
    return exposure
