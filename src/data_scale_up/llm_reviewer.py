"""LLM-based review system for robot recording data generation.

This module provides multi-level review mechanisms to ensure generated objects,
causal graphs, and tasks meet robot recording requirements.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from src.datastructure.causal_object import CausalObject
import src.llm.qwen_api as qwen_api


@dataclass
class ReviewResult:
    """Generic review result container."""

    approved: bool
    overall_score: float
    dimension_scores: Dict[str, float] = field(default_factory=dict)
    issues: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    raw_response: Optional[str] = None


@dataclass
class ObjectItemReview:
    """Review result for a single object."""

    name: str
    scores: Dict[str, float] = field(default_factory=dict)
    issues: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)


@dataclass
class ObjectReviewResult(ReviewResult):
    """Detailed review result for object list."""

    item_reviews: List[ObjectItemReview] = field(default_factory=list)


@dataclass
class GraphReviewResult(ReviewResult):
    """Detailed review result for causal graph."""

    problematic_edges: List[Tuple[str, str, str]] = field(default_factory=list)


class ObjectReviewer:
    """Review discovered objects against robot recording criteria."""

    def __init__(
        self,
        min_overall_score: float = 0.7,
        max_retries: int = 2,
        api_call_fn: Optional[Any] = None,
    ) -> None:
        self.min_overall_score = min_overall_score
        self.max_retries = max_retries
        self._call_fn = api_call_fn or qwen_api.call_qwen_chat

    def review(
        self,
        objects: Sequence[CausalObject],
        task_scene: str,
        temperature: float = 0.3,
    ) -> ObjectReviewResult:
        """Review a list of objects.

        Args:
            objects: List of CausalObject instances to review
            task_scene: Description of the task/scene context
            temperature: LLM temperature for review

        Returns:
            ObjectReviewResult with detailed scores and suggestions
        """
        object_list = self._objects_to_dict_list(objects)

        messages = self._build_review_messages(object_list, task_scene)

        for attempt in range(self.max_retries + 1):
            try:
                content = self._call_fn(messages, temperature=temperature)
                result = self._parse_review_response(content, objects)
                return result
            except Exception as e:
                if attempt == self.max_retries:
                    # Return a fallback result on final failure
                    return ObjectReviewResult(
                        approved=False,
                        overall_score=0.0,
                        issues=[f"Review API call failed: {e}"],
                        suggestions=["Please check API connectivity and retry"],
                        raw_response=None,
                    )
                # Retry with slightly higher temperature
                temperature = min(temperature + 0.1, 1.0)

        # Should not reach here
        return ObjectReviewResult(
            approved=False,
            overall_score=0.0,
            issues=["Unexpected review failure"],
        )

    def _objects_to_dict_list(self, objects: Sequence[CausalObject]) -> List[Dict]:
        """Convert CausalObjects to dict list for prompt."""
        return [obj.to_dict() for obj in objects]

    def _build_review_messages(
        self, object_list: List[Dict], task_scene: str
    ) -> List[Dict[str, str]]:
        """Build review prompt messages."""
        system_msg = (
            "你是物品审查专家。审查给定的物品列表是否符合机器人录制要求。\n\n"
            "审查维度（每项0-1分）：\n"
            "1. cost_reasonable: 成本是否合理(<50元)\n"
            "2. easily_available: 是否容易购买\n"
            "3. safe_to_operate: 操作安全性\n"
            "4. recording_friendly: 录制友好性（大小适中、视觉明显）\n"
            "5. diversity_good: 组合多样性（类别、材质、颜色差异）\n\n"
            "输出JSON格式：\n"
            '{\n'
            '  "approved": true/false,\n'
            '  "overall_score": 0-1,\n'
            '  "dimension_scores": {"cost_reasonable":0.9, ...},\n'
            '  "item_reviews": [{\n'
            '    "name": "物品名",\n'
            '    "scores": {"cost_reasonable":0.9, ...},\n'
            '    "issues": ["问题描述"],\n'
            '    "suggestions": ["改进建议"]\n'
            '  }],\n'
            '  "overall_issues": ["整体问题"],\n'
            '  "improvement_suggestions": ["改进建议"]\n'
            '}'
        )

        object_list_str = json.dumps(object_list, ensure_ascii=False, indent=2)
        user_msg = f"请审查以下物品列表：\n\n{object_list_str}\n\n任务场景：{task_scene}\n\n请按照系统提示的维度进行评分。"

        return [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

    def _parse_review_response(
        self, content: str, objects: Sequence[CausalObject]
    ) -> ObjectReviewResult:
        """Parse LLM review response."""
        try:
            # Try to extract JSON from content
            data = self._extract_json(content)
            if not data:
                raise ValueError("No JSON found in response")

            approved = data.get("approved", False)
            overall_score = float(data.get("overall_score", 0.0))
            dimension_scores = data.get("dimension_scores", {})
            overall_issues = data.get("overall_issues", [])
            improvement_suggestions = data.get("improvement_suggestions", [])

            # Parse individual item reviews
            item_reviews = []
            raw_item_reviews = data.get("item_reviews", [])
            for obj in objects:
                # Find matching review
                item_review = next(
                    (r for r in raw_item_reviews if r.get("name") == obj.name),
                    None,
                )
                if item_review:
                    item_reviews.append(
                        ObjectItemReview(
                            name=obj.name,
                            scores=item_review.get("scores", {}),
                            issues=item_review.get("issues", []),
                            suggestions=item_review.get("suggestions", []),
                        )
                    )
                else:
                    # Create default review if not found
                    item_reviews.append(
                        ObjectItemReview(
                            name=obj.name,
                            scores={},
                            issues=["No specific review provided"],
                        )
                    )

            return ObjectReviewResult(
                approved=approved and overall_score >= self.min_overall_score,
                overall_score=overall_score,
                dimension_scores=dimension_scores,
                issues=overall_issues,
                suggestions=improvement_suggestions,
                item_reviews=item_reviews,
                raw_response=content,
            )

        except Exception as e:
            return ObjectReviewResult(
                approved=False,
                overall_score=0.0,
                issues=[f"Failed to parse review response: {e}"],
                suggestions=["Please retry the review"],
                raw_response=content,
            )

    def _extract_json(self, content: str) -> Optional[Dict]:
        """Extract JSON object from content."""
        content = content.strip()
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass

        # Try to find JSON object
        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end != -1 and end > start:
            snippet = content[start : end + 1]
            try:
                return json.loads(snippet)
            except json.JSONDecodeError:
                return None
        return None


class GraphReviewer:
    """Review causal graphs for robot recording suitability."""

    def __init__(
        self,
        min_overall_score: float = 0.7,
        max_retries: int = 2,
        api_call_fn: Optional[Any] = None,
    ) -> None:
        self.min_overall_score = min_overall_score
        self.max_retries = max_retries
        self._call_fn = api_call_fn or qwen_api.call_qwen_chat

    def review(
        self,
        logic_graph: Dict[str, List[str]],
        objects: Sequence[CausalObject],
        temperature: float = 0.3,
    ) -> GraphReviewResult:
        """Review a causal graph.

        Args:
            logic_graph: Adjacency list representation of the graph
            objects: List of CausalObject instances in the graph
            temperature: LLM temperature for review

        Returns:
            GraphReviewResult with detailed scores and suggestions
        """
        edge_list = self._graph_to_edge_list(logic_graph)
        object_list = [obj.to_dict() for obj in objects]

        messages = self._build_review_messages(object_list, edge_list)

        for attempt in range(self.max_retries + 1):
            try:
                content = self._call_fn(messages, temperature=temperature)
                result = self._parse_review_response(content)
                return result
            except Exception as e:
                if attempt == self.max_retries:
                    return GraphReviewResult(
                        approved=False,
                        overall_score=0.0,
                        issues=[f"Review API call failed: {e}"],
                        suggestions=["Please check API connectivity and retry"],
                    )
                temperature = min(temperature + 0.1, 1.0)

        return GraphReviewResult(
            approved=False,
            overall_score=0.0,
            issues=["Unexpected review failure"],
        )

    def _graph_to_edge_list(
        self, logic_graph: Dict[str, List[str]]
    ) -> List[Tuple[str, str]]:
        """Convert adjacency list to edge list."""
        edges = []
        for parent, children in logic_graph.items():
            for child in children:
                edges.append((parent, child))
        return edges

    def _build_review_messages(
        self, object_list: List[Dict], edge_list: List[Tuple[str, str]]
    ) -> List[Dict[str, str]]:
        """Build review prompt messages."""
        system_msg = (
            "你是因果图审查专家。审查给定的因果图是否符合机器人操作要求。\n\n"
            "审查维度（每项0-1分）：\n"
            "1. logical_consistency: 因果逻辑是否符合物理规律\n"
            "2. robot_executable: 动作是否适合机器人执行（无需复杂力控制）\n"
            "3. visual_observable: 状态变化是否视觉可观测\n"
            "4. complexity_appropriate: 复杂度是否适中（节点数、边数合理）\n"
            "5. no_forbidden_edges: 无禁止边（如affordance→attribute的反向）\n"
            "6. recording_quality: 录制效果（动作时长、幅度适中）\n\n"
            "输出JSON格式：\n"
            '{\n'
            '  "approved": true/false,\n'
            '  "overall_score": 0-1,\n'
            '  "dimension_scores": {...},\n'
            '  "issues": ["问题描述"],\n'
            '  "suggested_fixes": ["修复建议"],\n'
            '  "problematic_edges": [["from","to","reason"]]\n'
            '}'
        )

        object_list_str = json.dumps(object_list, ensure_ascii=False, indent=2)
        edge_list_str = json.dumps([[u, v] for u, v in edge_list], ensure_ascii=False, indent=2)
        user_msg = (
            f"物品列表：\n{object_list_str}\n\n"
            f"因果图（边列表）：\n{edge_list_str}\n\n"
            "请按照系统提示的维度进行评分。"
        )

        return [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

    def _parse_review_response(self, content: str) -> GraphReviewResult:
        """Parse LLM review response."""
        try:
            data = self._extract_json(content)
            if not data:
                raise ValueError("No JSON found in response")

            approved = data.get("approved", False)
            overall_score = float(data.get("overall_score", 0.0))
            dimension_scores = data.get("dimension_scores", {})
            issues = data.get("issues", [])
            suggestions = data.get("suggested_fixes", data.get("suggestions", []))

            # Parse problematic edges
            problematic_edges = []
            raw_edges = data.get("problematic_edges", [])
            for edge_data in raw_edges:
                if isinstance(edge_data, (list, tuple)) and len(edge_data) >= 2:
                    from_node = edge_data[0]
                    to_node = edge_data[1]
                    reason = edge_data[2] if len(edge_data) > 2 else ""
                    problematic_edges.append((from_node, to_node, reason))

            return GraphReviewResult(
                approved=approved and overall_score >= self.min_overall_score,
                overall_score=overall_score,
                dimension_scores=dimension_scores,
                issues=issues,
                suggestions=suggestions,
                problematic_edges=problematic_edges,
                raw_response=content,
            )

        except Exception as e:
            return GraphReviewResult(
                approved=False,
                overall_score=0.0,
                issues=[f"Failed to parse review response: {e}"],
                suggestions=["Please retry the review"],
                raw_response=content,
            )

    def _extract_json(self, content: str) -> Optional[Dict]:
        """Extract JSON object from content."""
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


class TaskReviewer:
    """Review generated task descriptions for robot recording."""

    def __init__(
        self,
        min_overall_score: float = 0.7,
        max_retries: int = 2,
        api_call_fn: Optional[Any] = None,
    ) -> None:
        self.min_overall_score = min_overall_score
        self.max_retries = max_retries
        self._call_fn = api_call_fn or qwen_api.call_qwen_chat

    def review(
        self,
        task_description: str,
        objects: Sequence[CausalObject],
        task_scene: str,
        temperature: float = 0.3,
    ) -> ReviewResult:
        """Review a task description.

        Args:
            task_description: The generated task description text
            objects: List of CausalObject instances involved
            task_scene: Description of the task/scene context
            temperature: LLM temperature for review

        Returns:
            ReviewResult with detailed scores and suggestions
        """
        object_list = [obj.to_dict() for obj in objects]
        messages = self._build_review_messages(
            task_scene, task_description, object_list
        )

        for attempt in range(self.max_retries + 1):
            try:
                content = self._call_fn(messages, temperature=temperature)
                result = self._parse_review_response(content)
                return result
            except Exception as e:
                if attempt == self.max_retries:
                    return ReviewResult(
                        approved=False,
                        overall_score=0.0,
                        issues=[f"Review API call failed: {e}"],
                        suggestions=["Please check API connectivity and retry"],
                    )
                temperature = min(temperature + 0.1, 1.0)

        return ReviewResult(
            approved=False,
            overall_score=0.0,
            issues=["Unexpected review failure"],
        )

    def _build_review_messages(
        self, task_scene: str, task_description: str, object_list: List[Dict]
    ) -> List[Dict[str, str]]:
        """Build review prompt messages."""
        system_msg = (
            "你是任务审查专家。审查生成的任务描述是否适合机器人录制。\n\n"
            "审查维度（每项0-1分）：\n"
            "1. clarity: 描述是否清晰易懂\n"
            "2. executability: 机器人是否可以执行\n"
            "3. safety: 操作是否安全\n"
            "4. recording_quality: 录制效果（时长、动作幅度）\n"
            "5. diversity: 是否与其他任务有足够差异\n\n"
            "输出JSON格式：\n"
            '{\n'
            '  "approved": true/false,\n'
            '  "overall_score": 0-1,\n'
            '  "dimension_scores": {"clarity":0.9, ...},\n'
            '  "issues": ["问题"],\n'
            '  "suggestions": ["建议"]\n'
            '}'
        )

        object_list_str = json.dumps(object_list, ensure_ascii=False, indent=2)
        user_msg = (
            f"任务场景：{task_scene}\n\n"
            f"任务描述：{task_description}\n\n"
            f"物品列表：{object_list_str}\n\n"
            "请审查该任务是否适合机器人录制。"
        )

        return [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

    def _parse_review_response(self, content: str) -> ReviewResult:
        """Parse LLM review response."""
        try:
            data = self._extract_json(content)
            if not data:
                raise ValueError("No JSON found in response")

            approved = data.get("approved", False)
            overall_score = float(data.get("overall_score", 0.0))
            dimension_scores = data.get("dimension_scores", {})
            issues = data.get("issues", [])
            suggestions = data.get("suggestions", [])

            return ReviewResult(
                approved=approved and overall_score >= self.min_overall_score,
                overall_score=overall_score,
                dimension_scores=dimension_scores,
                issues=issues,
                suggestions=suggestions,
                raw_response=content,
            )

        except Exception as e:
            return ReviewResult(
                approved=False,
                overall_score=0.0,
                issues=[f"Failed to parse review response: {e}"],
                suggestions=["Please retry the review"],
                raw_response=content,
            )

    def _extract_json(self, content: str) -> Optional[Dict]:
        """Extract JSON object from content."""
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


class ReviewOrchestrator:
    """Orchestrate multi-level review process."""

    def __init__(
        self,
        object_reviewer: Optional[ObjectReviewer] = None,
        graph_reviewer: Optional[GraphReviewer] = None,
        task_reviewer: Optional[TaskReviewer] = None,
        auto_retry: bool = True,
        max_iterations: int = 3,
    ) -> None:
        self.object_reviewer = object_reviewer or ObjectReviewer()
        self.graph_reviewer = graph_reviewer or GraphReviewer()
        self.task_reviewer = task_reviewer or TaskReviewer()
        self.auto_retry = auto_retry
        self.max_iterations = max_iterations

    def full_review(
        self,
        objects: Sequence[CausalObject],
        logic_graph: Dict[str, List[str]],
        task_description: str,
        task_scene: str,
    ) -> Dict[str, Any]:
        """Run full review pipeline on all components.

        Returns:
            Dict with review results for each component and overall status
        """
        results = {
            "object_review": None,
            "graph_review": None,
            "task_review": None,
            "overall_approved": False,
            "issues_summary": [],
        }

        # Review objects
        obj_result = self.object_reviewer.review(objects, task_scene)
        results["object_review"] = obj_result

        if not obj_result.approved:
            results["issues_summary"].extend(
                [f"Object: {issue}" for issue in obj_result.issues]
            )

        # Review graph
        graph_result = self.graph_reviewer.review(logic_graph, objects)
        results["graph_review"] = graph_result

        if not graph_result.approved:
            results["issues_summary"].extend(
                [f"Graph: {issue}" for issue in graph_result.issues]
            )

        # Review task
        task_result = self.task_reviewer.review(task_description, objects, task_scene)
        results["task_review"] = task_result

        if not task_result.approved:
            results["issues_summary"].extend(
                [f"Task: {issue}" for issue in task_result.issues]
            )

        # Overall approval
        results["overall_approved"] = (
            obj_result.approved and graph_result.approved and task_result.approved
        )

        return results
