from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, Iterable, List, Optional, Tuple

from src.data_scale_up.micro_graph import MicroGraph

Graph = Dict[str, List[str]]
Edge = Tuple[str, str]


class GraphStitcher:
    """Combine multiple MicroGraph instances into a single DAG."""

    def __init__(
        self,
        min_confidence: float = 0.4,
        allow_duplicates: bool = False,
    ) -> None:
        self.min_confidence = min_confidence
        self.allow_duplicates = allow_duplicates

    def stitch(self, micro_graphs: Iterable[MicroGraph], seed_graph: Optional[Graph] = None) -> Graph:
        graph: Graph = {node: list(children) for node, children in (seed_graph or {}).items()}
        for mg in sorted(micro_graphs, key=lambda g: g.confidence, reverse=True):
            if mg.confidence < self.min_confidence:
                continue
            for parent, child in mg.edges:
                self._maybe_add_edge(graph, parent, child)
        return graph

    def _maybe_add_edge(self, graph: Graph, parent: str, child: str) -> None:
        if parent == child:
            return
        if self._is_affordance_to_attribute(parent, child):
            return
        if parent not in graph:
            graph[parent] = []
        if child not in graph:
            graph.setdefault(child, [])
        if not self.allow_duplicates and child in graph[parent]:
            return
        if self._creates_cycle(graph, parent, child):
            return
        graph[parent].append(child)

    @staticmethod
    def _is_affordance_to_attribute(parent: str, child: str) -> bool:
        return ".affordance." in parent and ".attribute." in child

    def _creates_cycle(self, graph: Graph, parent: str, child: str) -> bool:
        graph[parent].append(child)
        try:
            has_cycle = not self._is_dag(graph)
        finally:
            graph[parent].pop()
        return has_cycle

    def _is_dag(self, graph: Graph) -> bool:
        indegree = defaultdict(int)
        for node in graph:
            indegree.setdefault(node, 0)
            for child in graph[node]:
                indegree[child] += 1
        queue = deque([node for node, deg in indegree.items() if deg == 0])
        visited = 0
        while queue:
            node = queue.popleft()
            visited += 1
            for child in graph.get(node, []):
                indegree[child] -= 1
                if indegree[child] == 0:
                    queue.append(child)
        return visited == len(indegree)
