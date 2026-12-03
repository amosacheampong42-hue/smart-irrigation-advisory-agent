"""Grid routing for the smart irrigation field."""
from heapq import heappop, heappush
from math import inf, sqrt


def astar(grid, start, goal, allow_diagonal=False):
    """Return (path, nodes_expanded) using A* search.

    Grid convention: 0 = traversable, 1 = blocked.
    Coordinates are (row, column).
    """
    if not isinstance(grid, (list, tuple)):
        raise TypeError("grid must be a two-dimensional sequence")
    if not grid or not grid[0]:
        raise ValueError("grid cannot be empty")
    rows, cols = len(grid), len(grid[0])
    if any(len(row) != cols for row in grid):
        raise ValueError("grid must be rectangular")

    def in_bounds(position):
        r, c = position
        return 0 <= r < rows and 0 <= c < cols

    def neighbours(position):
        r, c = position
        cardinal = ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
        diagonal = ((r - 1, c - 1), (r - 1, c + 1),
                    (r + 1, c - 1), (r + 1, c + 1))
        directions = cardinal + (diagonal if allow_diagonal else ())
        for neighbour in directions:
            if in_bounds(neighbour) and grid[neighbour[0]][neighbour[1]] != 1:
                yield neighbour

    def heuristic(a, b):
        if allow_diagonal:
            dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
            return min(dr, dc) * sqrt(2) + abs(dr - dc)
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    if not (in_bounds(start) and in_bounds(goal)):
        raise ValueError("start and goal must be inside the grid")
    if grid[start[0]][start[1]] == 1 or grid[goal[0]][goal[1]] == 1:
        raise ValueError("start and goal must be traversable")

    frontier = [(0.0, 0.0, start)]
    came_from = {start: None}
    cost = {start: 0.0}
    nodes_expanded = 0
    sequence = 0

    while frontier:
        _, _, current = heappop(frontier)
        nodes_expanded += 1
        if current == goal:
            path = []
            while current is not None:
                path.append(current)
                current = came_from[current]
            return path[::-1], nodes_expanded

        for neighbour in neighbours(current):
            dr = abs(neighbour[0] - current[0])
            dc = abs(neighbour[1] - current[1])
            step_cost = sqrt(2) if dr and dc else 1.0
            new_cost = cost[current] + step_cost
            if new_cost < cost.get(neighbour, inf):
                cost[neighbour] = new_cost
                came_from[neighbour] = current
                sequence += 1
                priority = new_cost + heuristic(neighbour, goal)
                heappush(frontier, (priority, sequence, neighbour))

    return None, nodes_expanded


def uniform_cost_search(grid, start, goal, allow_diagonal=False):
    """Uniform-cost search wrapper, useful as an uninformed baseline."""
    # UCS is a special case of A* with a zero heuristic.
    if not isinstance(grid, (list, tuple)) or not grid:
        raise ValueError("grid cannot be empty")
    from heapq import heappop, heappush
    rows, cols = len(grid), len(grid[0])
    if any(len(row) != cols for row in grid):
        raise ValueError("grid must be rectangular")
    def inside(p):
        return 0 <= p[0] < rows and 0 <= p[1] < cols
    if not (inside(start) and inside(goal)):
        raise ValueError("start and goal must be inside the grid")
    if grid[start[0]][start[1]] == 1 or grid[goal[0]][goal[1]] == 1:
        raise ValueError("start and goal must be traversable")

    frontier = [(0.0, 0, start)]
    came_from = {start: None}
    distance = {start: 0.0}
    sequence = 0
    expanded = 0
    while frontier:
        _, _, current = heappop(frontier)
        expanded += 1
        if current == goal:
            path = []
            while current is not None:
                path.append(current)
                current = came_from[current]
            return path[::-1], expanded
        r, c = current
        directions = [(r-1,c),(r+1,c),(r,c-1),(r,c+1)]
        if allow_diagonal:
            directions += [(r-1,c-1),(r-1,c+1),(r+1,c-1),(r+1,c+1)]
        for nxt in directions:
            if not inside(nxt) or grid[nxt[0]][nxt[1]] == 1:
                continue
            step = sqrt(2) if nxt[0] != r and nxt[1] != c else 1.0
            new_distance = distance[current] + step
            if new_distance < distance.get(nxt, inf):
                distance[nxt] = new_distance
                came_from[nxt] = current
                sequence += 1
                heappush(frontier, (new_distance, sequence, nxt))
    return None, expanded