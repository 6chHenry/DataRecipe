from typing import Any, Dict, List, Optional, Set, Tuple

def _topo_order(nodes: Set[str], edges: List[Tuple[str, str]]) -> List[str]:
    indeg = {n: 0 for n in nodes}
    adj: Dict[str, List[str]] = {n: [] for n in nodes}
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    q = [n for n in nodes if indeg[n] == 0]
    order: List[str] = []
    i = 0
    while i < len(q):
        u = q[i]
        i += 1
        order.append(u)
        for w in adj[u]:
            indeg[w] -= 1
            if indeg[w] == 0:
                q.append(w)
    if len(order) != len(nodes):
        return sorted(nodes)
    return order


def largest_connected_component_size(graph: Dict[str, List[str]]) -> int:
    """
    Compute the size of the largest connected component of a directed graph
    represented by adjacency lists. Connectivity is treated as undirected
    (i.e., an edge u->v connects u and v in the same component).

    Args:
        graph: mapping from node -> list of outgoing neighbors.

    Returns:
        The number of nodes in the largest connected component. Returns 0 for
        an empty graph.
    """
    if not graph:
        return 0

    # Collect all nodes (include nodes that appear only as targets)
    nodes: Set[str] = set(graph.keys())
    for u, vs in graph.items():
        for v in vs:
            nodes.add(v)

    # Build undirected adjacency
    undirected: Dict[str, Set[str]] = {n: set() for n in nodes}
    for u, vs in graph.items():
        for v in vs:
            undirected[u].add(v)
            undirected[v].add(u)

    # BFS/DFS to compute connected components
    visited: Set[str] = set()
    def dfs(start: str) -> int:
        stack = [start]
        count = 0
        visited.add(start)
        while stack:
            x = stack.pop()
            count += 1
            for nei in undirected.get(x, ()): 
                if nei not in visited:
                    visited.add(nei)
                    stack.append(nei)
        return count

    best = 0
    for n in nodes:
        if n not in visited:
            best = max(best, dfs(n))
    return best

