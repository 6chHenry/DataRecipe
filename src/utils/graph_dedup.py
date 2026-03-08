from __future__ import annotations

from typing import Iterable, List, Sequence, Set, Tuple

from src.data_scale_up.micro_graph import MicroGraph

Edge = Tuple[str, str]


def _jaccard(a: Set[str] | Set[Edge], b: Set[str] | Set[Edge]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def micro_graph_similarity(g1: MicroGraph, g2: MicroGraph) -> float:
    """Compute a structural similarity score between two micro graphs.

    The score is the average of node-level and edge-level Jaccard similarities.
    Returns a value in [0, 1].
    """

    nodes1, nodes2 = set(g1.nodes), set(g2.nodes)
    edges1, edges2 = set(g1.edges), set(g2.edges)
    node_sim = _jaccard(nodes1, nodes2)
    edge_sim = _jaccard(edges1, edges2)
    return (node_sim + edge_sim) / 2.0


def filter_unique_graphs(
    micro_graphs: Iterable[MicroGraph],
    *,
    threshold: float = 0.8,
    seed_graphs: Sequence[MicroGraph] | None = None,
) -> List[MicroGraph]:
    """Drop graphs that are too similar to earlier ones.

    Args:
        micro_graphs: Iterable of graphs to deduplicate.
        threshold: Similarity >= threshold is treated as duplicate.
        seed_graphs: Optional existing graphs to compare against; kept as-is.

    Returns:
        A list of graphs preserving original order where each graph's
        similarity to any retained graph is below the threshold.
    """

    kept: List[MicroGraph] = list(seed_graphs or [])
    for g in micro_graphs:
        is_dup = False
        for kept_graph in kept:
            if micro_graph_similarity(g, kept_graph) >= threshold:
                is_dup = True
                break
        if not is_dup:
            kept.append(g)
    # Only return the new items, not the seeds
    if seed_graphs:
        return kept[len(seed_graphs) :]
    return kept


def logic_graph_signature(graph: dict[str, list[str]]) -> Tuple[frozenset[str], frozenset[Edge]]:
    nodes = set(graph.keys()) | {child for children in graph.values() for child in children}
    edges: Set[Edge] = set()
    for parent, children in graph.items():
        for child in children:
            edges.add((parent, child))
    return frozenset(nodes), frozenset(edges)


def logic_graph_similarity(g1: dict[str, list[str]], g2: dict[str, list[str]]) -> float:
    nodes1, edges1 = logic_graph_signature(g1)
    nodes2, edges2 = logic_graph_signature(g2)
    node_sim = _jaccard(set(nodes1), set(nodes2))
    edge_sim = _jaccard(set(edges1), set(edges2))
    return (node_sim + edge_sim) / 2.0
