from __future__ import annotations

import itertools
import json
import random
from typing import Iterable, List, Optional, Sequence

from src.datastructure.causal_object import CausalObject
from src.data_scale_up.micro_graph import MicroGraph, MicroGraphPool
from src.llm.llm_query import CausalLLM, llm_chat_messages
from prompts.prompt_builder import build_micro_graph_messages


class MicroGraphBuilder:
    """Generate small high-confidence causal graphs and push them into a pool."""

    def __init__(
        self,
        pool: Optional[MicroGraphPool] = None,
        storage_path: str = "database/micro_graphs.json",
    ) -> None:
        self.pool = pool or MicroGraphPool(storage_path)

    def generate_micro_graphs(
        self,
        objects: Sequence[CausalObject],
        group_size: int = 3,
        max_groups_per_object: int = 5,
        temperature: float = 0.2,
        client: Optional[CausalLLM] = None,
        use_api: bool = False,
        persist: bool = True,
    ) -> List[MicroGraph]:
        micro_graphs: List[MicroGraph] = []
        for obj in objects:
            node_candidates = obj.get_all_nodes()
            if len(node_candidates) < 2:
                continue
            groups = list(self._pick_groups(node_candidates, group_size, max_groups_per_object))
            for group in groups:
                mg = self._query_llm_for_group(group, obj, temperature, client, use_api)
                if mg is None:
                    continue
                micro_graphs.append(mg)
        if micro_graphs and persist:
            self.pool.extend(micro_graphs)
        return micro_graphs

    def _pick_groups(
        self,
        nodes: Sequence[str],
        group_size: int,
        limit: int,
    ) -> Iterable[Sequence[str]]:
        min_size = min(2, len(nodes))
        max_size = max(min(group_size, len(nodes)), min_size)
        combos: List[Sequence[str]] = []
        for size in range(min_size, max_size + 1):
            combos.extend(itertools.combinations(nodes, size))
        random.shuffle(combos)
        return combos[:limit]

    def _query_llm_for_group(
        self,
        group: Sequence[str],
        obj: CausalObject,
        temperature: float,
        client: Optional[CausalLLM],
        use_api: bool,
    ) -> Optional[MicroGraph]:
        node_context = self._describe_nodes(group, obj)
        messages = build_micro_graph_messages(group, node_context)
        content = llm_chat_messages(messages=messages, temperature=temperature, client=client, use_api=use_api)
        micro_graph = self._parse_micro_graph_response(content, group, obj)
        return micro_graph

    def _describe_nodes(self, nodes: Sequence[str], obj: CausalObject) -> List[str]:
        descriptions: List[str] = []
        for node in nodes:
            parts = node.split(".")
            if len(parts) >= 3:
                category, kind, value = parts[0], parts[1], ".".join(parts[2:])
                role = "attribute" if kind == "attribute" else "affordance"
                descriptions.append(f"- {node}: {category} {role} `{value}`")
            else:
                descriptions.append(f"- {node}: {obj.category} related node")
        return descriptions

    def _parse_micro_graph_response(
        self,
        content: Optional[str],
        nodes: Sequence[str],
        obj: CausalObject,
    ) -> Optional[MicroGraph]:
        if not content:
            return self._fallback_graph(nodes, obj)
        payload = self._extract_json(content)
        if not isinstance(payload, dict):
            return self._fallback_graph(nodes, obj)
        parsed_nodes = payload.get("nodes")
        parsed_edges = payload.get("edges")
        if not isinstance(parsed_nodes, list) or not parsed_nodes:
            parsed_nodes = list(nodes)
        if not isinstance(parsed_edges, list):
            parsed_edges = []
        edges: List[tuple] = []
        for edge in parsed_edges:
            if isinstance(edge, (list, tuple)) and len(edge) == 2:
                edges.append((str(edge[0]), str(edge[1])))
        confidence = float(payload.get("confidence", 0.6))
        rationale = payload.get("rationale", payload.get("explanation", ""))
        metadata = {"object": obj.name}
        graph = MicroGraph(nodes=list(parsed_nodes), edges=edges, confidence=confidence, rationale=rationale or "", metadata=metadata)
        if not graph.edges:
            return self._fallback_graph(nodes, obj)
        return graph

    def _fallback_graph(self, nodes: Sequence[str], obj: CausalObject) -> Optional[MicroGraph]:
        nodes = list(nodes)
        if len(nodes) < 2:
            return None
        edges: List[tuple] = []
        for parent, children in obj.logic_graph.items():
            for child in children:
                if parent in nodes and child in nodes:
                    edges.append((parent, child))
        if not edges:
            edges = [(nodes[i], nodes[i + 1]) for i in range(len(nodes) - 1)]
        return MicroGraph(nodes=nodes, edges=edges, confidence=0.4, rationale="fallback", metadata={"object": obj.name})

    def _extract_json(self, content: str):
        content = content.strip()
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass
        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end != -1 and end > start:
            snippet = content[start : end + 1]
            try:
                return json.loads(snippet)
            except json.JSONDecodeError:
                return None
        return None
