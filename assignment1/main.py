import heapq
from collections import deque

graph = {
    'A': {'B': 2, 'C': 5, 'D': 1},
    'B': {'A': 2, 'D': 2, 'E': 3},
    'C': {'A': 5, 'D': 2, 'F': 3},
    'D': {'A': 1, 'B': 2, 'C': 2, 'E': 1, 'F': 4},
    'E': {'B': 3, 'D': 1, 'G': 2},
    'F': {'C': 3, 'D': 4, 'G': 1},
    'G': {'E': 2, 'F': 1, 'H': 3},
    'H': {'G': 3}
}

heuristic = {
    'A': 7, 'B': 6, 'C': 6, 'D': 4,
    'E': 2, 'F': 2, 'G': 1, 'H': 0
}

start = 'A'
goal  = 'H'


# ── DFS ──────────────────────────────────────────────────────────────────────
def dfs(graph, start, goal):
    stack = [(start, [start])]
    visited = set()
    nodes_expanded = 0
    while stack:
        node, path = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        nodes_expanded += 1
        if node == goal:
            return path, nodes_expanded
        for neighbor in reversed(list(graph[node])):   # reversed for left-to-right order
            if neighbor not in visited:
                stack.append((neighbor, path + [neighbor]))
    return None, nodes_expanded


# ── BFS ──────────────────────────────────────────────────────────────────────
def bfs(graph, start, goal):
    queue = deque([(start, [start])])
    visited = {start}
    nodes_expanded = 0
    while queue:
        node, path = queue.popleft()
        nodes_expanded += 1
        if node == goal:
            return path, nodes_expanded
        for neighbor in graph[node]:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, path + [neighbor]))
    return None, nodes_expanded


# ── UCS ──────────────────────────────────────────────────────────────────────
def ucs(graph, start, goal):
    # heap entries: (cost, node, path)
    heap = [(0, start, [start])]
    visited = {}
    nodes_expanded = 0
    while heap:
        cost, node, path = heapq.heappop(heap)
        if node in visited:
            continue
        visited[node] = cost
        nodes_expanded += 1
        if node == goal:
            return path, cost, nodes_expanded
        for neighbor, weight in graph[node].items():
            if neighbor not in visited:
                heapq.heappush(heap, (cost + weight, neighbor, path + [neighbor]))
    return None, float('inf'), nodes_expanded


# ── A* ───────────────────────────────────────────────────────────────────────
def astar(graph, start, goal, heuristic):
    # heap entries: (f, g, node, path)
    heap = [(heuristic[start], 0, start, [start])]
    visited = {}
    nodes_expanded = 0
    while heap:
        f, g, node, path = heapq.heappop(heap)
        if node in visited:
            continue
        visited[node] = g
        nodes_expanded += 1
        if node == goal:
            return path, g, nodes_expanded
        for neighbor, weight in graph[node].items():
            if neighbor not in visited:
                new_g = g + weight
                new_f = new_g + heuristic[neighbor]
                heapq.heappush(heap, (new_f, new_g, neighbor, path + [neighbor]))
    return None, float('inf'), nodes_expanded


# ── OPTIONAL: Battery-constrained UCS ────────────────────────────────────────
def ucs_battery(graph, start, goal, max_cost):
    heap = [(0, start, [start])]
    visited = {}
    nodes_expanded = 0
    while heap:
        cost, node, path = heapq.heappop(heap)
        if node in visited:
            continue
        visited[node] = cost
        nodes_expanded += 1
        if node == goal:
            return path, cost, nodes_expanded
        for neighbor, weight in graph[node].items():
            new_cost = cost + weight
            if neighbor not in visited and new_cost <= max_cost:
                heapq.heappush(heap, (new_cost, neighbor, path + [neighbor]))
    return None, float('inf'), nodes_expanded


# ── Run & compare ─────────────────────────────────────────────────────────────
dfs_path,  dfs_exp              = dfs(graph, start, goal)
bfs_path,  bfs_exp              = bfs(graph, start, goal)
ucs_path,  ucs_cost,  ucs_exp  = ucs(graph, start, goal)
ast_path,  ast_cost,  ast_exp  = astar(graph, start, goal, heuristic)

print("=" * 55)
print(f"{'Algorithm':<12} {'Path':<30} {'Cost/Steps':>10} {'Expanded':>8}")
print("=" * 55)
print(f"{'DFS':<12} {' → '.join(dfs_path):<30} {len(dfs_path)-1:>10} {dfs_exp:>8}")
print(f"{'BFS':<12} {' → '.join(bfs_path):<30} {len(bfs_path)-1:>10} {bfs_exp:>8}")
print(f"{'UCS':<12} {' → '.join(ucs_path):<30} {ucs_cost:>10} {ucs_exp:>8}")
print(f"{'A*':<12} {' → '.join(ast_path):<30} {ast_cost:>10} {ast_exp:>8}")
print("=" * 55)

# Optional battery demo
MAX_BATTERY = 8
bat_path, bat_cost, bat_exp = ucs_battery(graph, start, goal, MAX_BATTERY)
print(f"\n[Battery-constrained UCS, max_cost={MAX_BATTERY}]")
if bat_path:
    print(f"  Path: {' → '.join(bat_path)}, Cost: {bat_cost}, Expanded: {bat_exp}")
else:
    print("  No path found within battery limit.")