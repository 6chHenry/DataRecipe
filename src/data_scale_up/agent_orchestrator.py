from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

from src.data_scale_up.graph_stitcher import GraphStitcher
from src.data_scale_up.micro_graph import MicroGraph, MicroGraphPool
from src.data_scale_up.micro_graph_builder import MicroGraphBuilder
from src.datastructure.causal_object import CausalObject
from src.llm import qwen_api
from src.llm.llm_query import CausalLLM
import src.utils.graph_dedup as graph_dedup
from src.utils.topology import largest_connected_component_size

# Import new modules
from src.data_scale_up.llm_reviewer import (
    ObjectReviewer,
    GraphReviewer,
    TaskReviewer,
    ReviewOrchestrator,
)
from src.data_scale_up.diversity_planner import DiversityPlanner, DiversityTracker


@dataclass
class AgentOrchestratorConfig:
    qwen_temperature: float = 0.4
    qwen_top_p: float = 0.9
    enrich_after_qwen: bool = True
    qwen_review_enabled: bool = True
    qwen_review_max_edges: int = 8
    micro_group_size: int = 3
    micro_groups_per_object: int = 5
    micro_min_confidence: float = 0.4
    micro_pool_path: str = "database/micro_graphs.json"
    graph_dedup_similarity_threshold: float = 0.8
    max_iterations: int = 1
    min_new_edges: int = 0
    allow_duplicate_edges: bool = False
    # New review-related config
    enable_llm_review: bool = True
    object_review_threshold: float = 0.7
    graph_review_threshold: float = 0.7
    task_review_threshold: float = 0.7
    max_review_retries: int = 2
    # Diversity config
    enable_diversity_planning: bool = True
    diversity_target_score: float = 0.7
    auto_enhance_diversity: bool = True


class QualityControlAgent:
    """Quality checks for micro-graphs and stitched graphs."""

    def __init__(self, min_confidence: float = 0.4) -> None:
        self.min_confidence = min_confidence

    def filter_micro_graphs(self, micro_graphs: Iterable[MicroGraph]) -> List[MicroGraph]:
        filtered: List[MicroGraph] = []
        for mg in micro_graphs:
            if mg.confidence < self.min_confidence:
                continue
            edges = self._filter_edges(mg.edges)
            if not edges:
                continue
            cleaned = MicroGraph(
                nodes=list(mg.nodes),
                edges=edges,
                confidence=mg.confidence,
                rationale=mg.rationale,
                source=mg.source,
                metadata=mg.metadata,
                graph_id=mg.graph_id,
                created_at=mg.created_at,
            )
            filtered.append(cleaned)
        filtered.sort(key=lambda g: g.confidence, reverse=True)
        return filtered

    def _filter_edges(self, edges: Iterable[tuple[str, str]]) -> List[tuple[str, str]]:
        cleaned: List[tuple[str, str]] = []
        for parent, child in edges:
            if parent == child:
                continue
            if self._is_affordance_to_attribute(parent, child):
                continue
            cleaned.append((parent, child))
        return cleaned

    @staticmethod
    def _is_affordance_to_attribute(parent: str, child: str) -> bool:
        return ".affordance." in parent and ".attribute." in child

    def is_valid_logic_graph(self, graph: Dict[str, List[str]]) -> bool:
        indegree: Dict[str, int] = {node: 0 for node in graph}
        for node, children in graph.items():
            indegree.setdefault(node, 0)
            for child in children:
                indegree[child] = indegree.get(child, 0) + 1
                if node == child:
                    return False
                if self._is_affordance_to_attribute(node, child):
                    return False
        queue: List[str] = [n for n, deg in indegree.items() if deg == 0]
        visited = 0
        while queue:
            node = queue.pop()
            visited += 1
            for child in graph.get(node, []):
                indegree[child] -= 1
                if indegree[child] == 0:
                    queue.append(child)
        return visited == len(indegree)


@dataclass
class OrchestrationReport:
    strategy_used: str
    lcc_size: int
    fallback_chain: List[str] = field(default_factory=list)
    micro_graph_count: int = 0
    micro_graph_deduped: int = 0
    iterations: int = 1
    # New fields for review and diversity
    review_results: Optional[Dict[str, Any]] = None
    diversity_score: float = 0.0
    diversity_coverage: Dict[str, List[str]] = field(default_factory=dict)


class AgentOrchestrator:
    """Coordinate agents to produce a high-quality logic graph with review and diversity support."""

    def __init__(self, config: Optional[AgentOrchestratorConfig] = None) -> None:
        self.config = config or AgentOrchestratorConfig()
        self.qc = QualityControlAgent(min_confidence=self.config.micro_min_confidence)

        # Initialize reviewers
        if self.config.enable_llm_review:
            self.object_reviewer = ObjectReviewer(
                min_overall_score=self.config.object_review_threshold,
                max_retries=self.config.max_review_retries,
            )
            self.graph_reviewer = GraphReviewer(
                min_overall_score=self.config.graph_review_threshold,
                max_retries=self.config.max_review_retries,
            )
            self.task_reviewer = TaskReviewer(
                min_overall_score=self.config.task_review_threshold,
                max_retries=self.config.max_review_retries,
            )
            self.review_orchestrator = ReviewOrchestrator(
                object_reviewer=self.object_reviewer,
                graph_reviewer=self.graph_reviewer,
                task_reviewer=self.task_reviewer,
            )
        else:
            self.object_reviewer = None
            self.graph_reviewer = None
            self.task_reviewer = None
            self.review_orchestrator = None

        # Initialize diversity planner
        if self.config.enable_diversity_planning:
            self.diversity_planner = DiversityPlanner(
                target_diversity_score=self.config.diversity_target_score,
            )
            self.diversity_tracker = DiversityTracker()
        else:
            self.diversity_planner = None
            self.diversity_tracker = None

    def build_logic_graph(
        self,
        objects: Sequence[CausalObject],
        *,
        correlations: Optional[Dict] = None,
        model: Optional[Any] = None,
        use_api: bool = False,
        use_qwen_api_graph: bool = False,
        micro_first: bool = False,
        task_scene: str = "",
    ) -> tuple[Dict[str, List[str]], OrchestrationReport]:
        """Build logic graph with optional review and diversity tracking.

        Args:
            objects: List of CausalObject instances
            correlations: Optional correlation data
            model: Optional LLM model
            use_api: Whether to use API for LLM calls
            use_qwen_api_graph: Whether to use Qwen API for graph generation
            micro_first: Whether to try micro-graph approach first
            task_scene: Optional task scene description for review

        Returns:
            Tuple of (logic_graph, report)
        """
        fallback_chain: List[str] = []
        logic_graph: Dict[str, List[str]] = {}
        strategy_used = ""
        micro_stats: tuple[int, int] = (0, 0)
        review_results: Optional[Dict[str, Any]] = None

        # Calculate diversity metrics
        diversity_score = 0.0
        diversity_coverage: Dict[str, List[str]] = {}
        if self.diversity_tracker:
            self.diversity_tracker.add_task(list(objects))
            div_report = self.diversity_tracker.get_diversity_report()
            diversity_score = div_report.get("diversity_score", 0.0)

        # Try Qwen API graph generation
        if use_qwen_api_graph:
            logic_graph = self._try_qwen_api(objects, model=model)
            strategy_used = "qwen_api"
            if not logic_graph:
                fallback_chain.append("qwen_api_failed")
                logic_graph = {}

            # Optional enrichment
            if logic_graph and self.config.enrich_after_qwen:
                discovered = self._full_discovery(objects, correlations, model, use_api)
                for node in discovered:
                    logic_graph.setdefault(node, [])
                for parent, children in discovered.items():
                    for child in children:
                        if child not in logic_graph[parent]:
                            logic_graph[parent].append(child)
                fallback_chain.append("enriched_after_qwen")

        # Try micro-graph approach
        if micro_first and not logic_graph:
            logic_graph, micro_stats = self._micro_graph_workflow(objects, model=model, use_api=use_api)
            strategy_used = strategy_used or "micro_graph"
            if not logic_graph:
                fallback_chain.append("micro_graph_failed")

        # Fallback to full discovery
        if not logic_graph:
            logic_graph = self._full_discovery(objects, correlations, model, use_api)
            strategy_used = strategy_used or "full_discovery"

        # Post-process review and enrichment
        added_edges: List[tuple[str, str]] = []
        if logic_graph and self.config.qwen_review_enabled:
            added_edges = self._review_and_enrich_with_qwen(objects, logic_graph)
            if added_edges:
                fallback_chain.append("qwen_review_added")

        # LLM-based review
        if self.review_orchestrator and task_scene and logic_graph:
            # Generate task description for review
            from src.llm.llm_text_generator import generate_task_description
            task_description = generate_task_description(logic_graph, client=None, use_api=use_api)

            review_results = self.review_orchestrator.full_review(
                objects=list(objects),
                logic_graph=logic_graph,
                task_description=task_description,
                task_scene=task_scene,
            )

            if not review_results.get("overall_approved", True):
                fallback_chain.append("review_flagged_issues")

        report = OrchestrationReport(
            strategy_used=strategy_used,
            lcc_size=largest_connected_component_size(logic_graph),
            fallback_chain=fallback_chain,
            micro_graph_count=micro_stats[0],
            micro_graph_deduped=micro_stats[1],
            iterations=1,
            review_results=review_results,
            diversity_score=diversity_score,
            diversity_coverage=diversity_coverage,
        )
        return logic_graph, report

    def build_diverse_task_batch(
        self,
        task_scene: str,
        num_variants: int,
        objects_per_variant: int,
        use_api: bool = False,
        use_qwen_api_graph: bool = False,
        micro_first: bool = False,
    ) -> List[Dict[str, Any]]:
        """Build multiple diverse task variants.

        Args:
            task_scene: Base task scene description
            num_variants: Number of diverse variants to generate
            objects_per_variant: Number of objects per variant
            use_api: Whether to use API for LLM calls
            use_qwen_api_graph: Whether to use Qwen API for graph generation
            micro_first: Whether to try micro-graph approach first

        Returns:
            List of task results with objects, graphs, and diversity info
        """
        if not self.diversity_planner:
            raise RuntimeError("Diversity planning is not enabled in config")

        # Get diverse object combinations
        diversity_plans = self.diversity_planner.plan_diverse_combinations(
            task_scene=task_scene,
            num_combinations=num_variants,
            objects_per_combination=objects_per_variant,
        )

        results = []
        for i, plan in enumerate(diversity_plans):
            # Build logic graph for this combination
            logic_graph, report = self.build_logic_graph(
                objects=plan.objects,
                use_api=use_api,
                use_qwen_api_graph=use_qwen_api_graph,
                micro_first=micro_first,
                task_scene=task_scene,
            )

            # Generate task description
            from src.llm.llm_text_generator import generate_all_texts
            texts = generate_all_texts(logic_graph, client=None, use_api=use_api)

            result = {
                "variant_id": f"variant_{i}",
                "objects": [obj.to_dict() for obj in plan.objects],
                "logic_graph": logic_graph,
                "task_description": texts.get("task", ""),
                "emergency": texts.get("emergency", ""),
                "recovery": texts.get("recovery", ""),
                "diversity_score": plan.diversity_score,
                "diversity_coverage": plan.coverage,
                "diversity_rationale": plan.rationale,
                "orchestration_report": {
                    "strategy_used": report.strategy_used,
                    "lcc_size": report.lcc_size,
                    "fallback_chain": report.fallback_chain,
                    "review_results": report.review_results,
                },
            }
            results.append(result)

        return results

    def get_diversity_report(self) -> Dict[str, Any]:
        """Get comprehensive diversity report for all generated tasks."""
        if not self.diversity_tracker:
            return {"error": "Diversity tracking is not enabled"}

        report = self.diversity_tracker.get_diversity_report()
        suggestions = self.diversity_tracker.suggest_diversity_improvements()
        report["improvement_suggestions"] = suggestions
        return report

    def _try_qwen_api(self, objects: Sequence[CausalObject], model: Optional[Any]) -> Dict[str, List[str]]:
        try:
            return qwen_api.generate_causal_graph_with_qwen(
                list(objects),
                temperature=self.config.qwen_temperature,
                top_p=self.config.qwen_top_p,
                api_key=None,
                api_base=None,
                model=None,
            )
        except Exception:
            return {}

    # --- Qwen post-review to suggest extra edges (cross-object friendly) ---
    def _review_and_enrich_with_qwen(
        self,
        objects: Sequence[CausalObject],
        logic_graph: Dict[str, List[str]],
    ) -> List[tuple[str, str]]:
        try:
            node_set = set(logic_graph.keys()) | {c for vs in logic_graph.values() for c in vs}
            for obj in objects:
                node_set.update(obj.get_all_nodes())
            node_list = sorted(node_set)
            existing_edges = [(u, v) for u, vs in logic_graph.items() for v in vs]

            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a causal graph auditor. Given nodes and existing edges, "
                        "propose a few additional plausible directed edges between *any* nodes, including across different objects. "
                        "Return JSON: {\"edges\": [[\"parent\", \"child\"], ...]} with at most "
                        f"{self.config.qwen_review_max_edges} edges. Avoid self-loops and duplicate existing edges."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Nodes:\n" + "\n".join(f"- {n}" for n in node_list)
                        + "\n\nExisting edges:\n"
                        + ("\n".join(f"- {u} -> {v}" for u, v in existing_edges) if existing_edges else "- none")
                        + "\n\nReturn only JSON: {\"edges\": [[\"parent\", \"child\"]]}"
                    ),
                },
            ]

            content = qwen_api.call_qwen_chat(
                messages,
                temperature=self.config.qwen_temperature,
                top_p=self.config.qwen_top_p,
                api_key=None,
                api_base=None,
                model=None,
            )
            suggestions = qwen_api._extract_edges_from_content(content)
            added: List[tuple[str, str]] = []
            for parent, child in suggestions:
                if parent == child:
                    continue
                if parent not in logic_graph:
                    logic_graph[parent] = []
                logic_graph.setdefault(child, [])
                if child not in logic_graph[parent]:
                    logic_graph[parent].append(child)
                    added.append((parent, child))
            return added
        except Exception:
            return []

    def _micro_graph_workflow(
        self,
        objects: Sequence[CausalObject],
        *,
        model: Optional[Any],
        use_api: bool,
    ) -> tuple[Dict[str, List[str]], tuple[int, int]]:
        pool = MicroGraphPool(self.config.micro_pool_path)
        builder = MicroGraphBuilder(pool=pool)
        client = model if isinstance(model, CausalLLM) else None

        # Generate but let us handle persistence after dedup
        generated = builder.generate_micro_graphs(
            objects=objects,
            group_size=self.config.micro_group_size,
            max_groups_per_object=self.config.micro_groups_per_object,
            client=client,
            use_api=use_api,
            persist=False,
        )

        # Dedup against existing pool to avoid near-duplicates
        existing_graphs = pool.list()
        unique_new = graph_dedup.filter_unique_graphs(
            generated,
            threshold=self.config.graph_dedup_similarity_threshold,
            seed_graphs=existing_graphs,
        )
        if unique_new:
            pool.extend(unique_new, persist=True)

        usable_graphs = self.qc.filter_micro_graphs(pool.list())
        if not usable_graphs:
            return {}, (len(generated), len(unique_new))

        stitcher = GraphStitcher(
            min_confidence=self.config.micro_min_confidence,
            allow_duplicates=self.config.allow_duplicate_edges,
        )
        stitched = stitcher.stitch(usable_graphs)
        stitched = {node: list(children) for node, children in stitched.items()}
        return stitched, (len(generated), len(unique_new))

    def _full_discovery(
        self,
        objects: Sequence[CausalObject],
        correlations: Optional[Dict],
        model: Optional[Any],
        use_api: bool,
    ) -> Dict[str, List[str]]:
        from src.data_scale_up.causal_discovery import CausalDiscoveryAlgorithm

        algo = CausalDiscoveryAlgorithm()
        _ = algo.discover_causal_relationships(objects=list(objects), correlations=correlations, model=model, use_api=use_api)
        return {node: list(children) for node, children in algo.result_graph.items()}
