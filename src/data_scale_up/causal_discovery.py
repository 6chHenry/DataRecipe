"""
Causal Discovery 

"""
import os
import json
import re
import logging
from typing import List, Set, Dict, Optional, Any, Tuple
from collections import deque
from src.datastructure.causal_object import CausalObject
from src.llm.llm_query import llm_chat_messages, CausalLLM
from prompts.prompt_builder import build_zero_degree_messages, build_expansion_messages
from src.utils.correlation import build_correlation_evidence

class CausalDiscoveryAlgorithm:
    """Causal Discovery Algorithm class"""
    
    def __init__(self):
        # adjacency list representation of the graph
        self.result_graph: Dict[str, List[str]] = {}
        self.all_nodes: Set[str] = set()
    # Removed unused fields: visited and queue
    
    def discover_causal_relationships(
        self,
        objects: List[CausalObject],
        correlations: Optional[dict] = None,
        model: Optional[Any] = None,
        use_api: bool = False,
    ) -> List[Tuple[str, str]]:
        """
        LLM based Causal Discovery Algorithm
        """
        self._initialize_graph(objects)
        print("DEBUG: Initialized graph with nodes:", self.all_nodes)
        zero_degree_nodes = self._get_zero_degree_nodes()
        print("DEBUG: Zero in-degree nodes:", zero_degree_nodes)

        # Initialize queue and visited set for BFS
        queue = deque(zero_degree_nodes)  # Initialize queue with zero degree nodes
        visited = set()  # Initialize visited set

        # Process nodes with zero in-degree
        print("DEBUG: Processing zero in-degree nodes...")
        self._process_zero_degree_nodes(zero_degree_nodes, model, use_api, correlations)

        # Perform BFS expansion
        print("DEBUG: Starting BFS expansion...")
        self._bfs_expansion(queue, visited, model, use_api, correlations)

        # Collect edges from result_graph as (parent, child) tuples
        edges: List[Tuple[str, str]] = []
        for parent, children in self.result_graph.items():
            for child in children:
                edges.append((parent, child))
        return edges

    def _initialize_graph(self, causal_objects: List[CausalObject]):
        """Initialize result_graph"""
        self.result_graph.clear()
        self.all_nodes.clear()
        
        for obj in causal_objects:
            self.all_nodes.update(obj.get_all_nodes())
        
        for node in self.all_nodes:
            self.result_graph[node] = []
        
        for obj in causal_objects:
            for from_node, to_nodes in obj.logic_graph.items():
                for to_node in to_nodes:
                    if from_node in self.all_nodes and to_node in self.all_nodes:
                        if to_node not in self.result_graph[from_node]:
                            self.result_graph[from_node].append(to_node)
    
    def _get_zero_degree_nodes(self) -> List[str]:
        in_degree = {node: 0 for node in self.all_nodes}
        
        for from_node, to_nodes in self.result_graph.items():
            for to_node in to_nodes:
                in_degree[to_node] += 1
                
        print("DEBUG: In-degrees:", in_degree)
        return [node for node in self.all_nodes if in_degree[node] == 0]
    
    def _process_zero_degree_nodes(
        self,
        nodes: List[str],
        model: Optional[Any],
        use_api: bool,
        correlations: Optional[dict],
    ):
        for node in nodes:
            # Exclude self from candidates to avoid querying self-loops
            filtered_candidates = [
                n for n in nodes
                if n != node and n not in self.result_graph.get(node, [])
            ]
            if not filtered_candidates:
                continue
            candidate_targets = self._query_llm_zero_degree(
                node, filtered_candidates, model=model, use_api=use_api, correlations=correlations
            )
            print(f"DEBUG: Zero in-degree node '{node}' -> selected children: {candidate_targets}")
            for target in candidate_targets:
                if self._is_valid_edge(node, target):
                    if target not in self.result_graph[node]:
                        self.result_graph[node].append(target)
                        print(f"\033[92mDEBUG: Added edge (zero-degree) {node} -> {target}\033[0m")
    
    # Note: removed unused internal queue helpers
    
    def _bfs_expansion(
        self,
        queue: deque,
        visited: Set[str],
        model: Optional[Any],
        use_api: bool,
        correlations: Optional[dict],
    ):
        while queue:
            current_node = queue.popleft()
            print(f"DEBUG: Expanding node: {current_node}")
            logging.info(f"Expanding node: {current_node}")
            visited.add(current_node) 
            
            # Get potential children (unvisited, not self, not already connected from current_node)
            potential_children = [
                n for n in self.all_nodes
                if n not in visited and n != current_node and n not in self.result_graph.get(current_node, [])
            ]
            print(f"DEBUG: Potential children for '{current_node}' ({len(potential_children)}): {potential_children}")
            
            if not potential_children:
                print(f"DEBUG: No potential children for '{current_node}', continue.")
                continue

            new_edges = self._query_llm_expansion(
                current_node, potential_children, model, use_api, correlations
            )
            print(f"\033[92mDEBUG: LLM returned expansion edges for '{current_node}': {new_edges}\033[0m")
            added_any = False
            for parent, child in new_edges:
                if self._is_valid_edge(parent, child):
                    if child not in self.result_graph[parent]:
                        self.result_graph[parent].append(child)
                        print(f"DEBUG: Added edge {parent} -> {child}")
                    
                    if child not in visited and child not in queue:
                        queue.append(child)
                        print(f"DEBUG: Enqueued child '{child}'. Queue: {list(queue)}")
                    added_any = True
                else:
                    print(f"DEBUG: Skipped invalid edge {parent} -> {child}")

            # Proactively enqueue candidates if no new edges were added this round
            if not added_any:
                for cand in potential_children:
                    if cand not in visited and cand not in queue:
                        queue.append(cand)
                        print(f"DEBUG: Proactively enqueued '{cand}'. Queue: {list(queue)}")
    
    def _is_valid_edge(self, from_node: str, to_node: str) -> bool:
        """
        DAG detection
        Check if the edge is valid (mainly for cycle detection)
        """
        if from_node == to_node:
            return False
        
        if from_node in self.result_graph and to_node in self.result_graph[from_node]:
            return False
        
        return self._is_dag_after_adding_edge(from_node, to_node)
    
    def _is_dag_after_adding_edge(self, from_node: str, to_node: str) -> bool:
        """DAG Detection"""
        if from_node not in self.result_graph:
            self.result_graph[from_node] = []
        
        original_targets = self.result_graph[from_node].copy()
        if to_node not in self.result_graph[from_node]:
            self.result_graph[from_node].append(to_node)
        
        has_cycle = self._has_cycle()
        
        self.result_graph[from_node] = original_targets
        
        return not has_cycle
    
    def _has_cycle(self) -> bool:
        """cycle check"""
        visited = set()
        rec_stack = set()
        
        def dfs(node: str) -> bool:
            visited.add(node)
            rec_stack.add(node)
            
            if node in self.result_graph:
                for neighbor in self.result_graph[node]:
                    if neighbor not in visited:
                        if dfs(neighbor):
                            return True
                    elif neighbor in rec_stack:
                        return True
            
            rec_stack.remove(node)
            return False
        
        for node in self.all_nodes:
            if node not in visited:
                if dfs(node):
                    return True
        return False
    
    def _query_llm_zero_degree(
        self,
        node: str,
        candidates: List[str],
        model: Optional[Any],
        use_api: bool,
        correlations: Optional[dict],
    ) -> List[str]:
        """
        Query LLM to determine which of `candidates` are direct children of `node`.
        Used to bootstrap edges among zero in-degree nodes.
        Returns a list of candidate names selected as children.
        """
        if not candidates:
            return []

        candidate_list = ", ".join([f'"{c}"' for c in candidates])
        print("DEBUG: Candidates for node", node, ":", candidate_list)

        correlation_evidence = build_correlation_evidence(node, candidates, correlations)

        messages = build_zero_degree_messages(
            node=node, candidates=candidates, correlation_evidence=correlation_evidence
        )
        temperature = 0.7
        client = model if isinstance(model, CausalLLM) else None
        content = llm_chat_messages(
            messages=messages,
            temperature=temperature,
            client=client,
            use_api=use_api,
        )
        if not content:
            return []

        # Parse response as a JSON list of names
        try:
            arr = json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r"\[.*\]", content, re.DOTALL)
            try:
                arr = json.loads(match.group(0)) if match else []
            except (json.JSONDecodeError, AttributeError):
                arr = []
        if not isinstance(arr, list):
            return []

        cand_set = set(candidates)
        selected: List[str] = []
        seen: Set[str] = set()
        for item in arr:
            if isinstance(item, str) and item in cand_set and item not in seen:
                selected.append(item)
                seen.add(item)
        return selected

    def _query_llm_expansion(
        self,
        node: str,
        candidates: List[str],
        model: Optional[Any],
        use_api: bool,
        correlations: Optional[dict],
    ) -> List[Tuple[str, str]]:
        """
        Queries the LLM to find causal relationships between a node and a list of candidates.
        Returns a list of (parent, child) tuples.
        """
        if not candidates:
            return []

        # Exclude self defensively
        # Exclude self and already-connected edges defensively
        candidates = [c for c in candidates if c != node and c not in self.result_graph.get(node, [])]
        if not candidates:
            return []

        candidate_list = ", ".join([f'"{c}"' for c in candidates])

        correlation_evidence = build_correlation_evidence(node, candidates, correlations)

        messages = build_expansion_messages(
            node=node, candidates=candidates, correlation_evidence=correlation_evidence
        )
        temperature = float(os.getenv("CAUSAL_LLM_TEMPERATURE", "0.7"))
        client = model if isinstance(model, CausalLLM) else None
        content = llm_chat_messages(
            messages=messages,
            temperature=temperature,
            client=client,
            use_api=use_api,
        )
        if not content:
            return []

        # --- Parse output robustly ---
        pairs: List[Tuple[str, str]] = []
        data: Any = None
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}|\[.*\]", content, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group(0))
                except Exception:
                    data = None

        candidate_set = set(candidates)
        if isinstance(data, dict) and isinstance(data.get("causal_pairs"), list):
            for item in data["causal_pairs"]:
                if (
                    isinstance(item, (list, tuple)) and len(item) == 2
                    and isinstance(item[0], str) and isinstance(item[1], str)
                    and item[0] == node and item[1] in candidate_set
                ):
                    pairs.append((item[0], item[1]))
        elif isinstance(data, list):
            # Accept list of strings (children) or list of [parent, child]
            for item in data:
                if isinstance(item, str):
                    if item in candidate_set:
                        pairs.append((node, item))
                elif isinstance(item, (list, tuple)) and len(item) == 2:
                    p, c = item
                    if p == node and isinstance(c, str) and c in candidate_set:
                        pairs.append((p, c))

        # Deduplicate while preserving order
        seen: Set[Tuple[str, str]] = set()
        unique_pairs: List[Tuple[str, str]] = []
        for p in pairs:
            if p not in seen:
                unique_pairs.append(p)
                seen.add(p)
        return unique_pairs
