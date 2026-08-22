import heapq
import math
import numpy as np

# 8-connected grid neighborhood offsets
NEI8 = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1)
]

def dist(p1, p2):
    """Euclidean distance between two 2D points p1 and p2."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def path_length(path):
    """
    Computes the total Euclidean length of a discrete or continuous path.
    path is a list of coordinates [(y0, x0), (y1, x1), ...]
    """
    if len(path) < 2:
        return 0.0
    length = 0.0
    for i in range(len(path) - 1):
        length += dist(path[i], path[i+1])
    return float(length)

def path_hazard_exposure(path, grid):
    """
    Computes the cumulative hazard exposure along a path on a hazard grid.
    path is a list of coordinates [(y0, x0), (y1, x1), ...]
    grid is a 2D numpy array of hazard values H' in [0, 1]
    For waypoints that are non-integer or spaced apart, samples densely along segments.
    """
    if len(path) == 0:
        return 0.0
    if len(path) == 1:
        y, x = int(round(path[0][0])), int(round(path[0][1]))
        y = max(0, min(grid.shape[0] - 1, y))
        x = max(0, min(grid.shape[1] - 1, x))
        return float(grid[y, x])
        
    exposure = 0.0
    for i in range(len(path) - 1):
        p1 = path[i]
        p2 = path[i+1]
        seg_d = dist(p1, p2)
        steps = max(1, int(math.ceil(seg_d / 0.5)))
        for s in range(steps):
            t = s / steps
            y = int(round(p1[0] + t * (p2[0] - p1[0])))
            x = int(round(p1[1] + t * (p2[1] - p1[1])))
            y = max(0, min(grid.shape[0] - 1, y))
            x = max(0, min(grid.shape[1] - 1, x))
            exposure += grid[y, x] * (seg_d / steps)
            
    # Include the final goal point
    gy, gx = int(round(path[-1][0])), int(round(path[-1][1]))
    gy = max(0, min(grid.shape[0] - 1, gy))
    gx = max(0, min(grid.shape[1] - 1, gx))
    exposure += grid[gy, gx] * 0.5
    return float(exposure)

def line_of_sight(p1, p2, grid, threshold=0.85):
    """
    Checks line of sight between p1 and p2 on the hazard grid.
    Returns (is_clear, avg_hazard) where is_clear is True if max hazard < threshold.
    """
    seg_d = dist(p1, p2)
    if seg_d < 1e-6:
        y, x = int(round(p1[0])), int(round(p1[1]))
        if 0 <= y < grid.shape[0] and 0 <= x < grid.shape[1]:
            h = grid[y, x]
            return (h < threshold, float(h))
        return (False, 1.0)
        
    num_samples = max(2, int(math.ceil(seg_d / 0.8)))
    t_vals = np.linspace(0.0, 1.0, num_samples)
    ys = np.clip(np.round(p1[0] + t_vals * (p2[0] - p1[0])).astype(int), 0, grid.shape[0] - 1)
    xs = np.clip(np.round(p1[1] + t_vals * (p2[1] - p1[1])).astype(int), 0, grid.shape[1] - 1)
    
    samples = grid[ys, xs]
    if np.any(samples >= threshold):
        return (False, 1.0)
    return (True, float(np.mean(samples)))

# =========================================================================
# 1. Standard A*
# =========================================================================
def astar(grid, start, goal, lambda_h=2.0, threshold=0.85):
    """
    Standard A* search on 8-connected grid with hazard-weighted cost.
    Cost J = distance + lambda_h * hazard
    Returns: (path, expansions, success)
    """
    size_y, size_x = grid.shape
    open_heap = []
    # (f_score, g_score, (y, x))
    start_h = dist(start, goal)
    heapq.heappush(open_heap, (start_h, 0.0, start))
    
    g_costs = {start: 0.0}
    parents = {start: None}
    closed_set = set()
    expansions = 0
    
    while open_heap:
        f, g, curr = heapq.heappop(open_heap)
        
        if curr in closed_set:
            continue
        closed_set.add(curr)
        expansions += 1
        
        if curr == goal:
            # Reconstruct path
            path = []
            p = curr
            while p is not None:
                path.append(p)
                p = parents[p]
            path.reverse()
            return path, expansions, True
            
        cy, cx = curr
        for dy, dx in NEI8:
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < size_y and 0 <= nx < size_x:
                h_val = grid[ny, nx]
                if h_val >= threshold:
                    continue
                step_d = math.hypot(dy, dx)
                edge_cost = step_d + lambda_h * h_val
                tentative_g = g + edge_cost
                neighbor = (ny, nx)
                
                if neighbor not in g_costs or tentative_g < g_costs[neighbor]:
                    g_costs[neighbor] = tentative_g
                    parents[neighbor] = curr
                    h_cost = dist(neighbor, goal)
                    f_cost = tentative_g + h_cost
                    heapq.heappush(open_heap, (f_cost, tentative_g, neighbor))
                    
    return [], expansions, False

# =========================================================================
# 2. Weighted A*
# =========================================================================
def weighted_astar(grid, start, goal, weight=1.5, lambda_h=2.0, threshold=0.85):
    """
    Weighted A* search with static heuristic weight w > 1.
    f(n) = g(n) + w * h(n)
    Returns: (path, expansions, success)
    """
    size_y, size_x = grid.shape
    open_heap = []
    start_h = dist(start, goal)
    heapq.heappush(open_heap, (weight * start_h, 0.0, start))
    
    g_costs = {start: 0.0}
    parents = {start: None}
    closed_set = set()
    expansions = 0
    
    while open_heap:
        f, g, curr = heapq.heappop(open_heap)
        
        if curr in closed_set:
            continue
        closed_set.add(curr)
        expansions += 1
        
        if curr == goal:
            path = []
            p = curr
            while p is not None:
                path.append(p)
                p = parents[p]
            path.reverse()
            return path, expansions, True
            
        cy, cx = curr
        for dy, dx in NEI8:
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < size_y and 0 <= nx < size_x:
                h_val = grid[ny, nx]
                if h_val >= threshold:
                    continue
                step_d = math.hypot(dy, dx)
                edge_cost = step_d + lambda_h * h_val
                tentative_g = g + edge_cost
                neighbor = (ny, nx)
                
                if neighbor not in g_costs or tentative_g < g_costs[neighbor]:
                    g_costs[neighbor] = tentative_g
                    parents[neighbor] = curr
                    h_cost = dist(neighbor, goal)
                    f_cost = tentative_g + weight * h_cost
                    heapq.heappush(open_heap, (f_cost, tentative_g, neighbor))
                    
    return [], expansions, False

# =========================================================================
# 3. Adaptive Weighted A*
# =========================================================================
def adaptive_weighted_astar(grid, start, goal, w_min=1.0, w_max=2.0, lambda_h=2.0, threshold=0.85):
    """
    Risk-Adaptive Weighted A* search.
    Dynamically adjusts heuristic weight according to local risk:
    w(n) = w_min + (w_max - w_min) * (1.0 - H'(n)/threshold)
    In low-hazard open regions, higher weight accelerates progress;
    In high-hazard regions, weight approaches 1.0 for conservative path optimality.
    Returns: (path, expansions, success)
    """
    size_y, size_x = grid.shape
    open_heap = []
    
    init_w = w_max - (w_max - w_min) * (grid[start[0], start[1]] / threshold)
    start_h = dist(start, goal)
    heapq.heappush(open_heap, (init_w * start_h, 0.0, start))
    
    g_costs = {start: 0.0}
    parents = {start: None}
    closed_set = set()
    expansions = 0
    
    while open_heap:
        f, g, curr = heapq.heappop(open_heap)
        
        if curr in closed_set:
            continue
        closed_set.add(curr)
        expansions += 1
        
        if curr == goal:
            path = []
            p = curr
            while p is not None:
                path.append(p)
                p = parents[p]
            path.reverse()
            return path, expansions, True
            
        cy, cx = curr
        for dy, dx in NEI8:
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < size_y and 0 <= nx < size_x:
                h_val = grid[ny, nx]
                if h_val >= threshold:
                    continue
                step_d = math.hypot(dy, dx)
                edge_cost = step_d + lambda_h * h_val
                tentative_g = g + edge_cost
                neighbor = (ny, nx)
                
                if neighbor not in g_costs or tentative_g < g_costs[neighbor]:
                    g_costs[neighbor] = tentative_g
                    parents[neighbor] = curr
                    
                    # Adaptive weight based on local hazard
                    risk_ratio = min(1.0, max(0.0, h_val / threshold))
                    w_adapt = w_min + (w_max - w_min) * (1.0 - risk_ratio)
                    
                    h_cost = dist(neighbor, goal)
                    f_cost = tentative_g + w_adapt * h_cost
                    heapq.heappush(open_heap, (f_cost, tentative_g, neighbor))
                    
    return [], expansions, False

# =========================================================================
# 4. Theta* (Any-Angle Path Planning)
# =========================================================================
def theta_star(grid, start, goal, lambda_h=2.0, threshold=0.85):
    """
    Theta* any-angle path planning algorithm.
    Allows parent shortcutting if line of sight is clear, computing direct
    Euclidean distance and integrated hazard.
    Returns: (path, expansions, success)
    """
    size_y, size_x = grid.shape
    open_heap = []
    start_h = dist(start, goal)
    heapq.heappush(open_heap, (start_h, 0.0, start))
    
    g_costs = {start: 0.0}
    parents = {start: start}
    closed_set = set()
    expansions = 0
    
    while open_heap:
        f, g, curr = heapq.heappop(open_heap)
        
        if curr in closed_set:
            continue
        closed_set.add(curr)
        expansions += 1
        
        if curr == goal:
            path = []
            p = curr
            while p != parents[p]:
                path.append(p)
                p = parents[p]
            path.append(start)
            path.reverse()
            return path, expansions, True
            
        parent_curr = parents[curr]
        cy, cx = curr
        
        for dy, dx in NEI8:
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < size_y and 0 <= nx < size_x:
                if grid[ny, nx] >= threshold:
                    continue
                neighbor = (ny, nx)
                
                # Check line of sight from parent(curr) to neighbor (Theta* shortcut)
                is_clear, avg_h = line_of_sight(parent_curr, neighbor, grid, threshold)
                if is_clear:
                    shortcut_d = dist(parent_curr, neighbor)
                    tentative_g = g_costs[parent_curr] + shortcut_d + lambda_h * shortcut_d * avg_h
                    if neighbor not in g_costs or tentative_g < g_costs[neighbor]:
                        g_costs[neighbor] = tentative_g
                        parents[neighbor] = parent_curr
                        f_cost = tentative_g + dist(neighbor, goal)
                        heapq.heappush(open_heap, (f_cost, tentative_g, neighbor))
                else:
                    step_d = math.hypot(dy, dx)
                    edge_cost = step_d + lambda_h * grid[ny, nx]
                    tentative_g = g + edge_cost
                    if neighbor not in g_costs or tentative_g < g_costs[neighbor]:
                        g_costs[neighbor] = tentative_g
                        parents[neighbor] = curr
                        f_cost = tentative_g + dist(neighbor, goal)
                        heapq.heappush(open_heap, (f_cost, tentative_g, neighbor))
                        
    return [], expansions, False

# =========================================================================
# 5. Jump Point Search (JPS)
# =========================================================================
def jump_point_search(grid, start, goal, lambda_h=2.0, threshold=0.85, max_jump_limit=8):
    """
    Jump Point Search (JPS) for graded hazard grids.
    Prunes intermediate symmetric nodes along cardinal and diagonal ray jumps,
    drastically reducing node expansions.
    Returns: (path, expansions, success)
    """
    size_y, size_x = grid.shape
    open_heap = []
    start_h = dist(start, goal)
    heapq.heappush(open_heap, (start_h, 0.0, start))
    
    g_costs = {start: 0.0}
    parents = {start: None}
    closed_set = set()
    expansions = 0
    
    def _jump(y, x, dy, dx):
        accum_cost = 0.0
        cy, cx = y, x
        for _ in range(max_jump_limit):
            ny, nx = cy + dy, cx + dx
            if not (0 <= ny < size_y and 0 <= nx < size_x):
                return None, 0.0
            h_val = grid[ny, nx]
            if h_val >= threshold:
                return None, 0.0
                
            step_d = math.hypot(dy, dx)
            accum_cost += step_d + lambda_h * h_val
            
            if (ny, nx) == goal:
                return (ny, nx), accum_cost
                
            # Check for forced neighbors
            if dy != 0 and dx != 0: # Diagonal
                # Diagonal jump: check cardinal sub-jumps
                j_vert, _ = _jump(ny, nx, dy, 0)
                j_horiz, _ = _jump(ny, nx, 0, dx)
                if j_vert is not None or j_horiz is not None:
                    return (ny, nx), accum_cost
                # Check obstacles adjacent
                if (0 <= ny - dy < size_y and grid[ny - dy, nx] >= threshold and 0 <= nx + dx < size_x and grid[ny - dy, nx + dx] < threshold):
                    return (ny, nx), accum_cost
                if (0 <= nx - dx < size_x and grid[ny, nx - dx] >= threshold and 0 <= ny + dy < size_y and grid[ny + dy, nx - dx] < threshold):
                    return (ny, nx), accum_cost
            else: # Cardinal
                if dy != 0: # Vertical
                    if (0 <= cx + 1 < size_x and grid[ny, cx + 1] >= threshold and 0 <= ny + dy < size_y and grid[ny + dy, cx + 1] < threshold):
                        return (ny, nx), accum_cost
                    if (0 <= cx - 1 < size_x and grid[ny, cx - 1] >= threshold and 0 <= ny + dy < size_y and grid[ny + dy, cx - 1] < threshold):
                        return (ny, nx), accum_cost
                else: # Horizontal
                    if (0 <= cy + 1 < size_y and grid[cy + 1, nx] >= threshold and 0 <= nx + dx < size_x and grid[cy + 1, nx + dx] < threshold):
                        return (ny, nx), accum_cost
                    if (0 <= cy - 1 < size_y and grid[cy - 1, nx] >= threshold and 0 <= nx + dx < size_x and grid[cy - 1, nx + dx] < threshold):
                        return (ny, nx), accum_cost
                        
            cy, cx = ny, nx
            
        return (cy, cx), accum_cost
        
    while open_heap:
        f, g, curr = heapq.heappop(open_heap)
        
        if curr in closed_set:
            continue
        closed_set.add(curr)
        expansions += 1
        
        if curr == goal:
            path = []
            p = curr
            while p is not None:
                path.append(p)
                p = parents[p]
            path.reverse()
            return path, expansions, True
            
        cy, cx = curr
        for dy, dx in NEI8:
            jump_node, jump_cost = _jump(cy, cx, dy, dx)
            if jump_node is not None and jump_node != curr:
                tentative_g = g + jump_cost
                if jump_node not in g_costs or tentative_g < g_costs[jump_node]:
                    g_costs[jump_node] = tentative_g
                    parents[jump_node] = curr
                    f_cost = tentative_g + dist(jump_node, goal)
                    heapq.heappush(open_heap, (f_cost, tentative_g, jump_node))
                    
    # Fallback to A* if JPS finds no jump path
    return astar(grid, start, goal, lambda_h, threshold)

# =========================================================================
# 6. RRT* (Optimal Rapidly-exploring Random Tree)
# =========================================================================
def rrt_star(grid, start, goal, lambda_h=2.0, threshold=0.85, max_iter=800, step_size=3.0, goal_bias=0.20, rng=None):
    """
    RRT* optimal sampling-based path planning.
    Builds a tree in continuous 2D space optimizing path length + hazard cost.
    Returns: (path, expansions, success)
    """
    if rng is None:
        rng = np.random.default_rng(42)
    elif isinstance(rng, int):
        rng = np.random.default_rng(rng)
        
    size_y, size_x = grid.shape
    nodes = [(float(start[0]), float(start[1]))]
    parents = [0]
    costs = [0.0]
    
    goal_pt = (float(goal[0]), float(goal[1]))
    best_goal_idx = None
    best_goal_cost = float('inf')
    expansions = 0
    
    for i in range(max_iter):
        expansions += 1
        # Sample
        if rng.random() < goal_bias:
            q_rand = goal_pt
        else:
            q_rand = (rng.uniform(0, size_y - 1), rng.uniform(0, size_x - 1))
            
        # Find nearest
        dists = [dist(n, q_rand) for n in nodes]
        nearest_idx = int(np.argmin(dists))
        nearest_node = nodes[nearest_idx]
        
        # Steer
        d = dists[nearest_idx]
        if d < 1e-6:
            continue
        scale = min(1.0, step_size / d)
        q_new = (
            nearest_node[0] + scale * (q_rand[0] - nearest_node[0]),
            nearest_node[1] + scale * (q_rand[1] - nearest_node[1])
        )
        
        # Check collision & segment cost
        is_clear, avg_h = line_of_sight(nearest_node, q_new, grid, threshold)
        if not is_clear:
            continue
            
        seg_d = dist(nearest_node, q_new)
        new_cost = costs[nearest_idx] + seg_d + lambda_h * seg_d * avg_h
        
        # Find near neighbors for rewiring
        num_nodes = len(nodes)
        search_radius = min(12.0, max(step_size * 1.5, 25.0 * math.sqrt(math.log(num_nodes + 1) / (num_nodes + 1))))
        near_indices = [idx for idx, n in enumerate(nodes) if dist(n, q_new) <= search_radius]
        
        # Choose best parent
        min_cost = new_cost
        best_parent = nearest_idx
        
        for near_idx in near_indices:
            near_node = nodes[near_idx]
            near_d = dist(near_node, q_new)
            clear, near_avg_h = line_of_sight(near_node, q_new, grid, threshold)
            if clear:
                cand_cost = costs[near_idx] + near_d + lambda_h * near_d * near_avg_h
                if cand_cost < min_cost:
                    min_cost = cand_cost
                    best_parent = near_idx
                    
        new_idx = len(nodes)
        nodes.append(q_new)
        parents.append(best_parent)
        costs.append(min_cost)
        
        # Rewire near neighbors
        for near_idx in near_indices:
            if near_idx == best_parent:
                continue
            near_node = nodes[near_idx]
            near_d = dist(q_new, near_node)
            clear, near_avg_h = line_of_sight(q_new, near_node, grid, threshold)
            if clear:
                rewired_cost = min_cost + near_d + lambda_h * near_d * near_avg_h
                if rewired_cost < costs[near_idx]:
                    costs[near_idx] = rewired_cost
                    parents[near_idx] = new_idx
                    
        # Check connection to goal
        if dist(q_new, goal_pt) <= step_size * 1.5:
            clear_goal, goal_avg_h = line_of_sight(q_new, goal_pt, grid, threshold)
            if clear_goal:
                g_d = dist(q_new, goal_pt)
                total_to_goal = min_cost + g_d + lambda_h * g_d * goal_avg_h
                if total_to_goal < best_goal_cost:
                    best_goal_cost = total_to_goal
                    best_goal_idx = new_idx
                    
    if best_goal_idx is not None:
        path = [goal_pt]
        curr = best_goal_idx
        while curr != 0:
            path.append(nodes[curr])
            curr = parents[curr]
        path.append(nodes[0])
        path.reverse()
        return path, expansions, True
    else:
        # Fallback to nearest node or A* if RRT* fails
        path, astar_exp, success = astar(grid, start, goal, lambda_h, threshold)
        return path, expansions + astar_exp, success

# =========================================================================
# 7. Hybrid A* (Kinematic Pose Search)
# =========================================================================
def hybrid_astar(grid, start, goal, lambda_h=2.0, threshold=0.85, step_size=2.0, num_angles=16):
    """
    Kinematic Hybrid A* with continuous vehicle states (y, x, theta).
    Models UAV forward motion with turning angle primitives: [-pi/4, -pi/8, 0, pi/8, pi/4].
    Returns: (path, expansions, success)
    """
    size_y, size_x = grid.shape
    open_heap = []
    
    init_theta = math.atan2(goal[0] - start[0], goal[1] - start[1])
    start_state = (float(start[0]), float(start[1]), init_theta)
    
    start_h = dist(start, goal)
    heapq.heappush(open_heap, (start_h, 0.0, start_state))
    
    def _state_to_key(state):
        y, x, th = state
        # Discretize continuous state into 3D grid bins
        y_bin = int(round(y))
        x_bin = int(round(x))
        th_bin = int(round((th % (2 * math.pi)) / (2 * math.pi / num_angles))) % num_angles
        return (y_bin, x_bin, th_bin)
        
    start_key = _state_to_key(start_state)
    g_costs = {start_key: 0.0}
    parents = {start_key: None}
    state_records = {start_key: start_state}
    closed_set = set()
    expansions = 0
    
    # Turning angle primitives
    steer_angles = [-math.pi / 4, -math.pi / 8, 0.0, math.pi / 8, math.pi / 4]
    
    while open_heap:
        f, g, (cy, cx, c_th) = heapq.heappop(open_heap)
        curr_key = _state_to_key((cy, cx, c_th))
        
        if curr_key in closed_set:
            continue
        closed_set.add(curr_key)
        expansions += 1
        
        # Goal check: if close enough and line of sight is clear
        d_to_goal = math.hypot(goal[0] - cy, goal[1] - cx)
        if d_to_goal <= step_size * 1.5:
            clear_goal, avg_h = line_of_sight((cy, cx), goal, grid, threshold)
            if clear_goal:
                # Reconstruct path
                path = [goal]
                p_key = curr_key
                while p_key is not None:
                    st = state_records[p_key]
                    path.append((st[0], st[1]))
                    p_key = parents[p_key]
                path.reverse()
                return path, expansions, True
                
        for steer in steer_angles:
            n_th = (c_th + steer) % (2 * math.pi)
            ny = cy + step_size * math.sin(n_th)
            nx = cx + step_size * math.cos(n_th)
            
            if not (0 <= ny < size_y and 0 <= nx < size_x):
                continue
                
            clear, avg_h = line_of_sight((cy, cx), (ny, nx), grid, threshold)
            if not clear:
                continue
                
            step_cost = step_size + lambda_h * step_size * avg_h + (0.1 if steer != 0 else 0.0)
            tentative_g = g + step_cost
            next_state = (ny, nx, n_th)
            next_key = _state_to_key(next_state)
            
            if next_key not in g_costs or tentative_g < g_costs[next_key]:
                g_costs[next_key] = tentative_g
                parents[next_key] = curr_key
                state_records[next_key] = next_state
                h_cost = dist((ny, nx), goal)
                f_cost = tentative_g + h_cost
                heapq.heappush(open_heap, (f_cost, tentative_g, next_state))
                
    # Fallback to standard A* if Hybrid A* runs out of states
    path, astar_exp, success = astar(grid, start, goal, lambda_h, threshold)
    return path, expansions + astar_exp, success
