from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Sequence, Tuple


Edge = Tuple[str, str]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class MicroGraph:
    """Small causal graph snippet typically containing 2-3 nodes."""

    nodes: List[str]
    edges: List[Edge]
    confidence: float = 1.0
    rationale: str = ""
    source: str = "llm"
    metadata: Dict[str, str] = field(default_factory=dict)
    graph_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_at: str = field(default_factory=_now_iso)

    def __post_init__(self) -> None:
        self.nodes = sorted(dict.fromkeys(self.nodes))
        unique_edges: List[Edge] = []
        seen = set()
        for parent, child in self.edges:
            if parent == child:
                continue
            key = (parent, child)
            if key in seen:
                continue
            if parent not in self.nodes or child not in self.nodes:
                continue
            seen.add(key)
            unique_edges.append(key)
        self.edges = unique_edges
        self.confidence = float(max(0.0, min(1.0, self.confidence)))

    def to_dict(self) -> Dict:
        return {
            "graph_id": self.graph_id,
            "nodes": self.nodes,
            "edges": [[u, v] for u, v in self.edges],
            "confidence": self.confidence,
            "rationale": self.rationale,
            "source": self.source,
            "metadata": self.metadata,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "MicroGraph":
        return cls(
            graph_id=data.get("graph_id") or uuid.uuid4().hex,
            nodes=list(data.get("nodes", [])),
            edges=[tuple(edge) for edge in data.get("edges", []) if isinstance(edge, Sequence) and len(edge) == 2],
            confidence=float(data.get("confidence", 1.0)),
            rationale=data.get("rationale", ""),
            source=data.get("source", "llm"),
            metadata=dict(data.get("metadata", {})),
            created_at=data.get("created_at", _now_iso()),
        )


class MicroGraphPool:
    """Lightweight registry that stores and retrieves micro graphs from disk."""

    def __init__(self, storage_path: str = "database/micro_graphs.json") -> None:
        self.storage_path = storage_path
        self.graphs: List[MicroGraph] = []
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.storage_path):
            self.graphs = []
            return
        try:
            with open(self.storage_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            data = []
        if not isinstance(data, list):
            data = []
        self.graphs = [MicroGraph.from_dict(item) for item in data]

    def _persist(self) -> None:
        os.makedirs(os.path.dirname(self.storage_path), exist_ok=True)
        with open(self.storage_path, "w", encoding="utf-8") as f:
            json.dump([g.to_dict() for g in self.graphs], f, ensure_ascii=False, indent=2)

    def add(self, graph: MicroGraph, persist: bool = True) -> None:
        self.graphs.append(graph)
        if persist:
            self._persist()

    def extend(self, graphs: Iterable[MicroGraph], persist: bool = True) -> None:
        for g in graphs:
            self.graphs.append(g)
        if persist:
            self._persist()

    def list(self) -> List[MicroGraph]:
        return list(self.graphs)

    def filter_by_nodes(self, nodes: Sequence[str]) -> List[MicroGraph]:
        target = set(nodes)
        return [g for g in self.graphs if target.issubset(set(g.nodes))]

    def clear(self, persist: bool = True) -> None:
        self.graphs = []
        if persist:
            self._persist()
