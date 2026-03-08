from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable, Iterable, List, Mapping, Optional, Sequence

from src.datastructure.causal_object import CausalObject
import src.llm.qwen_api as qwen_api


@dataclass
class ObjectDiscoveryResult:
    objects: List[CausalObject]
    rejected: List[Mapping]
    diversity_score: float = 0.0
    review_feedback: Optional[Mapping] = None


class ObjectDiscoveryAgent:
    """Enhanced object discovery with robot recording constraints and diversity."""

    def __init__(
        self,
        default_name_prefix: str = "Object",
        enable_diversity: bool = True,
        min_diversity_score: float = 0.6,
    ) -> None:
        self.default_name_prefix = default_name_prefix
        self.enable_diversity = enable_diversity
        self.min_diversity_score = min_diversity_score

    def from_dicts(self, entries: Sequence[Mapping]) -> ObjectDiscoveryResult:
        """Convert raw dictionaries into CausalObject instances."""

        objects: List[CausalObject] = []
        rejected: List[Mapping] = []
        for idx, entry in enumerate(entries):
            category = str(entry.get("category", "")).strip()
            if not category:
                rejected.append(entry)
                continue
            name = str(entry.get("name") or f"{self.default_name_prefix}-{idx}")
            attributes = self._dedup_list(entry.get("attributes"))
            affordances = self._dedup_list(entry.get("affordances") or entry.get("affordance"))
            obj = CausalObject(category=category, name=name, attributes=attributes, affordance=affordances)

            logic_graph = entry.get("logic_graph") or {}
            if isinstance(logic_graph, Mapping):
                for parent, children in logic_graph.items():
                    if not isinstance(children, Iterable):
                        continue
                    for child in children:
                        obj.add_edge(str(parent), str(child))

            objects.append(obj)

        diversity_score = self._calculate_diversity_score(objects)
        return ObjectDiscoveryResult(objects=objects, rejected=rejected, diversity_score=diversity_score)

    def from_text_spans(self, spans: Sequence[str]) -> List[CausalObject]:
        """Trivial heuristic discovery from plain text spans."""

        return [CausalObject(category=span.strip(), name=span.strip()) for span in spans if span.strip()]

    def discover_with_llm(
        self,
        prompt: str,
        *,
        num_objects: int = 3,
        temperature: float = 0.6,
        top_p: float = 0.9,
        call_fn: Optional[Callable[..., str]] = None,
        task_scene: Optional[str] = None,
    ) -> ObjectDiscoveryResult:
        """Call Qwen/LLM to propose diverse objects with robot recording constraints.

        Args:
            prompt: User/task description to guide discovery.
            num_objects: How many objects to request.
            temperature/top_p: Sampling controls.
            call_fn: Injection point for testing; defaults to qwen_api.call_qwen_chat.
            task_scene: Optional explicit task scene description.
        """

        call = call_fn or qwen_api.call_qwen_chat
        scene = task_scene or prompt

        # Enforce English output and strong task relevance.
        system_msg = (
            "You are an expert in robot operation data collection. "
            "Discover everyday objects for the given task scene.\n\n"
            "Hard constraints:\n"
            "1) Keep every field in ENGLISH ONLY (category, name, attributes, affordances).\n"
            "2) Objects must be directly relevant to the task scene, not generic placeholder categories.\n"
            "3) Each object should be low-cost, safe, easy to buy, and camera-friendly.\n"
            "4) Prefer concrete object names like 'apple', 'plate', 'plastic bottle', not broad labels like 'kitchen supplies'.\n"
            "5) Keep attributes/affordances short (1-3 words each).\n\n"
            "Return ONLY a JSON array of objects, each with keys: "
            "category, name, attributes, affordances."
        )

        user_msg = (
            f"Task scene: {scene}\n\n"
            f"Discover {num_objects} objects suitable for robot manipulation.\n\n"
            "Requirements:\n"
            "1. Output must be ENGLISH ONLY.\n"
            "2. Objects must be specific and scene-grounded for this task.\n"
            "3. Avoid generic categories such as 'kitchen supplies', 'household items', 'container packaging'.\n"
            "4. Each object must include 2-4 attributes and 2-4 affordances.\n"
            "5. Keep objects common, low-cost, safe, and easy to record.\n\n"
            "Good example for fruit plating: apple, orange, plate, tongs.\n"
            "Bad example: kitchen supplies, household daily items.\n\n"
            'Return format: [{"category":"...","name":"...","attributes":["..."],"affordances":["..."]}]'
        )

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

        content = call(messages, temperature=temperature, top_p=top_p)
        parsed = self._extract_json_array(content)
        if not isinstance(parsed, list):
            return ObjectDiscoveryResult(
                objects=[],
                rejected=[{"raw": content, "error": "parse_failed"}],
                diversity_score=0.0
            )

        objects: List[CausalObject] = []
        rejected: List[Mapping] = []
        for entry in parsed:
            norm = self._normalize_entry(entry)
            if norm:
                objects.append(norm)
            else:
                rejected.append(entry if isinstance(entry, Mapping) else {"raw": entry})

        # Calculate diversity score
        diversity_score = self._calculate_diversity_score(objects)

        # If diversity is too low, try to enhance
        if self.enable_diversity and diversity_score < self.min_diversity_score and len(objects) >= 2:
            objects = self._enhance_diversity(objects)
            diversity_score = self._calculate_diversity_score(objects)

        return ObjectDiscoveryResult(
            objects=objects,
            rejected=rejected,
            diversity_score=diversity_score
        )

    def discover_diverse_batch(
        self,
        task_scene: str,
        num_combinations: int,
        objects_per_combination: int,
        temperature: float = 0.7,
        call_fn: Optional[Callable[..., str]] = None,
    ) -> List[ObjectDiscoveryResult]:
        """Discover multiple diverse combinations of objects.

        Args:
            task_scene: Description of the task/scene
            num_combinations: Number of different combinations to generate
            objects_per_combination: Number of objects per combination
            temperature: Sampling temperature
            call_fn: Optional API call function

        Returns:
            List of ObjectDiscoveryResult, each representing a diverse combination
        """
        call = call_fn or qwen_api.call_qwen_chat
        results = []

        for i in range(num_combinations):
            # Vary the temperature slightly for diversity
            temp = min(temperature + (i * 0.05), 1.0)

            # Add diversity hints based on combination index
            diversity_hint = self._get_diversity_hint(i)
            enhanced_scene = f"{task_scene}\n\n多样性要求：{diversity_hint}"

            result = self.discover_with_llm(
                prompt=enhanced_scene,
                num_objects=objects_per_combination,
                temperature=temp,
                call_fn=call,
                task_scene=task_scene,
            )
            results.append(result)

        return results

    def _get_diversity_hint(self, index: int) -> str:
        """Get diversity hint based on combination index."""
        hints = [
            "prefer objects from different functional categories",
            "prefer different materials (plastic, wood, metal, paper)",
            "prefer varied colors",
            "prefer varied sizes",
            "prefer varied shapes",
            "include at least one container-like object when relevant",
            "include at least one tool-like object when relevant",
        ]
        return hints[index % len(hints)]

    def _normalize_entry(self, entry: Mapping) -> Optional[CausalObject]:
        if not isinstance(entry, Mapping):
            return None
        category = str(entry.get("category", "")).strip()
        if not category:
            return None
        name = str(entry.get("name") or category).strip()
        attributes = self._dedup_list(entry.get("attributes"))
        affordances = self._dedup_list(entry.get("affordances") or entry.get("affordance"))
        return CausalObject(category=category, name=name, attributes=attributes, affordance=affordances)

    def _calculate_diversity_score(self, objects: List[CausalObject]) -> float:
        """Calculate diversity score for a set of objects."""
        if len(objects) < 2:
            return 0.0

        scores = []

        # Category diversity
        categories = set(obj.category for obj in objects)
        category_score = len(categories) / len(objects)
        scores.append(category_score)

        # Attribute diversity
        all_attrs = []
        for obj in objects:
            all_attrs.extend(obj.attributes)
        unique_attrs = len(set(all_attrs)) if all_attrs else 0
        total_attrs = len(all_attrs) if all_attrs else 1
        attr_score = unique_attrs / total_attrs
        scores.append(attr_score)

        # Affordance diversity
        all_affs = []
        for obj in objects:
            all_affs.extend(obj.affordance)
        unique_affs = len(set(all_affs)) if all_affs else 0
        total_affs = len(all_affs) if all_affs else 1
        aff_score = unique_affs / total_affs
        scores.append(aff_score)

        return sum(scores) / len(scores)

    def _enhance_diversity(self, objects: List[CausalObject]) -> List[CausalObject]:
        """Try to enhance diversity by modifying object attributes."""
        # Add variety colors if missing
        colors = ["red", "blue", "green", "yellow", "white", "black"]
        materials = ["plastic", "paper", "wood", "metal"]

        for i, obj in enumerate(objects):
            # Ensure each object has a color
            if not any(c in obj.attributes for c in colors):
                obj.attributes.append(colors[i % len(colors)])

            # Add material to some objects
            if i % 2 == 0 and not any(m in obj.attributes for m in materials):
                obj.attributes.append(materials[i % len(materials)])

        return objects

    @staticmethod
    def _extract_json_array(content: str):
        if not content:
            return None
        try:
            data = json.loads(content)
            return data
        except json.JSONDecodeError:
            pass
        # attempt to find JSON array substring
        start = content.find("[")
        end = content.rfind("]")
        if start != -1 and end != -1 and end > start:
            snippet = content[start : end + 1]
            try:
                return json.loads(snippet)
            except json.JSONDecodeError:
                return None
        return None

    @staticmethod
    def _dedup_list(values: Optional[Iterable]) -> List[str]:
        if not values:
            return []
        return list(dict.fromkeys(str(v).strip() for v in values if str(v).strip()))
