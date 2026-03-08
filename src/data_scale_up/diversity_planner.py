"""Diversity planning module for robot recording data generation.

This module provides strategies to ensure generated objects and tasks
have maximum diversity across multiple dimensions (category, material,
color, size, action types, etc.).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from src.datastructure.causal_object import CausalObject
import src.llm.qwen_api as qwen_api


@dataclass
class DiversityDimensions:
    """Define diversity dimensions for object selection."""

    # Category diversity
    categories: List[str] = field(default_factory=lambda: [
        "厨房用品", "文具办公", "家居日用", "玩具积木", "容器包装"
    ])

    # Material diversity
    materials: List[str] = field(default_factory=lambda: [
        "塑料", "纸质", "木质", "金属", "布料", "陶瓷", "玻璃"
    ])

    # Color diversity
    colors: List[str] = field(default_factory=lambda: [
        "红色", "蓝色", "绿色", "黄色", "白色", "黑色", "橙色", "紫色"
    ])

    # Size categories
    sizes: List[str] = field(default_factory=lambda: [
        "小型(3-8cm)", "中型(8-15cm)", "大型(15-25cm)"
    ])

    # Shape diversity
    shapes: List[str] = field(default_factory=lambda: [
        "圆形", "方形", "长条形", "不规则形", "球形"
    ])

    # Texture diversity
    textures: List[str] = field(default_factory=lambda: [
        "光滑", "粗糙", "柔软", "硬质", "有弹性"
    ])

    # Action type diversity
    action_types: List[str] = field(default_factory=lambda: [
        "抓取", "放置", "开启", "关闭", "倾倒", "堆叠", "移动", "按压"
    ])


@dataclass
class ObjectVariant:
    """A variant of an object with specific attributes."""

    base_object: CausalObject
    variant_id: str
    attributes_override: Dict[str, List[str]] = field(default_factory=dict)
    diversity_score: float = 0.0
    diversity_rationale: str = ""

    def to_causal_object(self) -> CausalObject:
        """Convert variant to CausalObject with overridden attributes."""
        obj = CausalObject(
            category=self.base_object.category,
            name=f"{self.base_object.name}_{self.variant_id}",
            attributes=self.attributes_override.get("attributes", self.base_object.attributes),
            affordance=self.attributes_override.get("affordances", self.base_object.affordance),
        )
        obj.logic_graph = dict(self.base_object.logic_graph)
        return obj


@dataclass
class DiversityPlan:
    """A planned combination of objects with diversity information."""

    objects: List[CausalObject]
    diversity_score: float
    coverage: Dict[str, List[str]]  # Which diversity dimensions are covered
    rationale: str


class DiversityPlanner:
    """Plan diverse object combinations for robot recording."""

    def __init__(
        self,
        dimensions: Optional[DiversityDimensions] = None,
        target_diversity_score: float = 0.7,
        api_call_fn: Optional[Any] = None,
    ) -> None:
        self.dimensions = dimensions or DiversityDimensions()
        self.target_diversity_score = target_diversity_score
        self._call_fn = api_call_fn or qwen_api.call_qwen_chat

    def plan_diverse_combinations(
        self,
        task_scene: str,
        num_combinations: int,
        objects_per_combination: int,
        temperature: float = 0.7,
    ) -> List[DiversityPlan]:
        """Generate multiple diverse object combinations.

        Args:
            task_scene: Description of the task/scene
            num_combinations: Number of different combinations to generate
            objects_per_combination: Number of objects per combination
            temperature: LLM temperature for generation

        Returns:
            List of DiversityPlan objects
        """
        messages = self._build_planning_messages(
            task_scene, num_combinations, objects_per_combination
        )

        try:
            content = self._call_fn(messages, temperature=temperature)
            plans = self._parse_planning_response(content, num_combinations)
            return plans
        except Exception as e:
            # Fallback to heuristic planning
            return self._heuristic_planning(
                task_scene, num_combinations, objects_per_combination
            )

    def _build_planning_messages(
        self, task_scene: str, num_combinations: int, objects_per_combination: int
    ) -> List[Dict[str, str]]:
        """Build planning prompt messages."""
        system_msg = (
            "你是多样性规划专家。为机器人录制任务规划具有多样性的物品组合。\n\n"
            "【多样性维度】\n"
            "1. 类别多样性：不同物品类别\n"
            "2. 材质多样性：塑料、木质、金属、纸质、布料等\n"
            "3. 颜色多样性：不同颜色组合\n"
            "4. 大小多样性：小型、中型、大型物品\n"
            "5. 动作多样性：抓取、放置、开启、倾倒等不同动作类型\n\n"
            "输出JSON格式：\n"
            '{\n'
            '  "object_combinations": [\n'
            '    {\n'
            '      "objects": [{"category":"...","name":"...","attributes":["..."],"affordances":["..."]}],\n'
            '      "diversity_score": 0-1,\n'
            '      "rationale": "多样性说明"\n'
            '    }\n'
            '  ],\n'
            '  "overall_diversity_plan": "整体规划说明"\n'
            '}'
        )

        user_msg = (
            f"任务场景：{task_scene}\n\n"
            f"需要生成 {num_combinations} 个不同的物品组合。\n\n"
            f"基础要求：\n"
            f"- 每个组合 {objects_per_combination} 个物品\n"
            f"- 成本不超过50元/物品\n"
            f"- 易于购买\n"
            f"- 录制友好\n\n"
            "请规划具有最大多样性的物品组合。"
        )

        return [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

    def _parse_planning_response(
        self, content: str, expected_combinations: int
    ) -> List[DiversityPlan]:
        """Parse LLM planning response."""
        try:
            data = self._extract_json(content)
            if not data:
                raise ValueError("No JSON found in response")

            plans = []
            combinations = data.get("object_combinations", [])

            for combo in combinations[:expected_combinations]:
                objects_data = combo.get("objects", [])
                objects = []
                for obj_data in objects_data:
                    obj = CausalObject(
                        category=obj_data.get("category", ""),
                        name=obj_data.get("name", ""),
                        attributes=obj_data.get("attributes", []),
                        affordance=obj_data.get("affordances", []),
                    )
                    objects.append(obj)

                diversity_score = float(combo.get("diversity_score", 0.5))
                rationale = combo.get("rationale", "")

                # Calculate actual coverage
                coverage = self._calculate_coverage(objects)

                plans.append(DiversityPlan(
                    objects=objects,
                    diversity_score=diversity_score,
                    coverage=coverage,
                    rationale=rationale,
                ))

            return plans

        except Exception as e:
            # Return empty list on failure
            return []

    def _heuristic_planning(
        self,
        task_scene: str,
        num_combinations: int,
        objects_per_combination: int,
    ) -> List[DiversityPlan]:
        """Fallback heuristic planning when LLM fails."""
        plans = []

        # Define object templates by category
        templates = {
            "厨房用品": [
                {"category": "苹果", "attrs": ["红色", "新鲜"], "affs": ["抓取", "放置"]},
                {"category": "香蕉", "attrs": ["黄色", "成熟"], "affs": ["抓取", "剥皮"]},
                {"category": "塑料碗", "attrs": ["蓝色", "空"], "affs": ["抓取", "放置", "盛装"]},
                {"category": "纸杯", "attrs": ["白色", "空"], "affs": ["抓取", "放置"]},
            ],
            "文具办公": [
                {"category": "铅笔", "attrs": ["黄色", "尖锐"], "affs": ["抓取", "书写"]},
                {"category": "橡皮", "attrs": ["白色", "柔软"], "affs": ["抓取", "擦拭"]},
                {"category": "回形针盒", "attrs": ["透明", "满"], "affs": ["抓取", "开启"]},
                {"category": "便签纸", "attrs": ["彩色", "整齐"], "affs": ["抓取", "粘贴"]},
            ],
            "家居日用": [
                {"category": "毛巾", "attrs": ["蓝色", "柔软"], "affs": ["抓取", "擦拭"]},
                {"category": "海绵", "attrs": ["黄色", "吸水"], "affs": ["抓取", "清洁"]},
                {"category": "收纳盒", "attrs": ["塑料", "空"], "affs": ["抓取", "放置", "收纳"]},
                {"category": "喷瓶", "attrs": ["透明", "满"], "affs": ["抓取", "喷洒"]},
            ],
            "玩具积木": [
                {"category": "积木块", "attrs": ["木质", "方形"], "affs": ["抓取", "堆叠"]},
                {"category": "塑料积木", "attrs": ["红色", "矩形"], "affs": ["抓取", "拼接"]},
                {"category": "海绵球", "attrs": ["蓝色", "柔软"], "affs": ["抓取", "滚动"]},
            ],
            "容器包装": [
                {"category": "塑料瓶", "attrs": ["透明", "满"], "affs": ["抓取", "开启", "倾倒"]},
                {"category": "纸盒", "attrs": ["棕色", "封闭"], "affs": ["抓取", "开启"]},
                {"category": "塑料袋", "attrs": ["透明", "空"], "affs": ["抓取", "盛装"]},
            ],
        }

        for i in range(num_combinations):
            objects = []
            used_categories = set()

            # Select from different categories for diversity
            available_categories = list(templates.keys())
            random.shuffle(available_categories)

            for j in range(min(objects_per_combination, len(available_categories))):
                category = available_categories[j]
                template = random.choice(templates[category])

                obj = CausalObject(
                    category=template["category"],
                    name=f"{template['category']}_{i}_{j}",
                    attributes=template["attrs"],
                    affordance=template["affs"],
                )
                objects.append(obj)
                used_categories.add(category)

            # Calculate diversity metrics
            diversity_score = self._calculate_diversity_score(objects)
            coverage = self._calculate_coverage(objects)

            plans.append(DiversityPlan(
                objects=objects,
                diversity_score=diversity_score,
                coverage=coverage,
                rationale=f"Heuristic planning using {len(used_categories)} different categories",
            ))

        return plans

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
        unique_attrs = len(set(all_attrs))
        total_attrs = len(all_attrs) if all_attrs else 1
        attr_score = unique_attrs / total_attrs
        scores.append(attr_score)

        # Affordance diversity
        all_affs = []
        for obj in objects:
            all_affs.extend(obj.affordance)
        unique_affs = len(set(all_affs))
        total_affs = len(all_affs) if all_affs else 1
        aff_score = unique_affs / total_affs
        scores.append(aff_score)

        return sum(scores) / len(scores)

    def _calculate_coverage(self, objects: List[CausalObject]) -> Dict[str, List[str]]:
        """Calculate which diversity dimensions are covered."""
        coverage = {
            "categories": [],
            "materials": [],
            "colors": [],
            "actions": [],
        }

        for obj in objects:
            # Category
            if obj.category not in coverage["categories"]:
                coverage["categories"].append(obj.category)

            # Check attributes for materials and colors
            for attr in obj.attributes:
                if attr in self.dimensions.materials and attr not in coverage["materials"]:
                    coverage["materials"].append(attr)
                if attr in self.dimensions.colors and attr not in coverage["colors"]:
                    coverage["colors"].append(attr)

            # Actions from affordances
            for aff in obj.affordance:
                if aff not in coverage["actions"]:
                    coverage["actions"].append(aff)

        return coverage

    def generate_object_variants(
        self,
        base_object: CausalObject,
        num_variants: int,
    ) -> List[ObjectVariant]:
        """Generate diverse variants of a base object.

        Args:
            base_object: The base CausalObject to create variants from
            num_variants: Number of variants to generate

        Returns:
            List of ObjectVariant instances
        """
        variants = []

        # Generate variants with different attributes
        available_colors = [c for c in self.dimensions.colors if c not in base_object.attributes]
        available_materials = [m for m in self.dimensions.materials if m not in base_object.attributes]
        available_sizes = self.dimensions.sizes

        for i in range(num_variants):
            variant_attrs = list(base_object.attributes)

            # Add or replace color
            if available_colors:
                color = random.choice(available_colors)
                # Remove existing color if present
                variant_attrs = [a for a in variant_attrs if a not in self.dimensions.colors]
                variant_attrs.append(color)

            # Add or replace material
            if available_materials and random.random() > 0.5:
                material = random.choice(available_materials)
                variant_attrs = [a for a in variant_attrs if a not in self.dimensions.materials]
                variant_attrs.append(material)

            # Add size
            if available_sizes:
                size = random.choice(available_sizes)
                variant_attrs = [a for a in variant_attrs if a not in self.dimensions.sizes]
                variant_attrs.append(size)

            variant = ObjectVariant(
                base_object=base_object,
                variant_id=f"variant_{i}",
                attributes_override={"attributes": variant_attrs},
                diversity_score=random.uniform(0.6, 0.9),
                diversity_rationale=f"Color/material variation from base object",
            )
            variants.append(variant)

        return variants

    def select_diverse_subset(
        self,
        objects: List[CausalObject],
        subset_size: int,
    ) -> List[CausalObject]:
        """Select a diverse subset of objects from a larger set.

        Uses greedy algorithm to maximize diversity.
        """
        if len(objects) <= subset_size:
            return objects

        selected = []
        remaining = list(objects)

        # Start with the object that has the most unique attributes
        remaining.sort(key=lambda obj: len(set(obj.attributes)), reverse=True)
        selected.append(remaining.pop(0))

        # Greedily add objects that maximize diversity
        while len(selected) < subset_size and remaining:
            best_obj = None
            best_diversity_gain = -1

            for obj in remaining:
                # Calculate diversity gain if we add this object
                test_set = selected + [obj]
                diversity_gain = self._calculate_diversity_score(test_set)

                if diversity_gain > best_diversity_gain:
                    best_diversity_gain = diversity_gain
                    best_obj = obj

            if best_obj:
                selected.append(best_obj)
                remaining.remove(best_obj)
            else:
                break

        return selected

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


class DiversityTracker:
    """Track diversity metrics across multiple generated tasks."""

    def __init__(self) -> None:
        self.generated_objects: List[CausalObject] = []
        self.category_counts: Dict[str, int] = {}
        self.attribute_counts: Dict[str, int] = {}
        self.affordance_counts: Dict[str, int] = {}

    def add_task(self, objects: List[CausalObject]) -> None:
        """Add objects from a new task to tracking."""
        self.generated_objects.extend(objects)

        for obj in objects:
            # Count categories
            self.category_counts[obj.category] = self.category_counts.get(obj.category, 0) + 1

            # Count attributes
            for attr in obj.attributes:
                self.attribute_counts[attr] = self.attribute_counts.get(attr, 0) + 1

            # Count affordances
            for aff in obj.affordance:
                self.affordance_counts[aff] = self.affordance_counts.get(aff, 0) + 1

    def get_diversity_report(self) -> Dict[str, Any]:
        """Generate a diversity report."""
        total_objects = len(self.generated_objects)

        if total_objects == 0:
            return {"total_objects": 0, "diversity_score": 0.0}

        # Calculate category diversity
        num_categories = len(self.category_counts)
        category_entropy = self._calculate_entropy(self.category_counts.values())

        # Calculate attribute diversity
        num_unique_attrs = len(self.attribute_counts)
        attr_entropy = self._calculate_entropy(self.attribute_counts.values())

        # Calculate affordance diversity
        num_unique_affs = len(self.affordance_counts)
        aff_entropy = self._calculate_entropy(self.affordance_counts.values())

        # Overall diversity score
        diversity_score = (
            (num_categories / max(num_categories, 5)) * 0.4 +
            (category_entropy / max(category_entropy, 1.0)) * 0.2 +
            (num_unique_attrs / max(num_unique_attrs, 20)) * 0.2 +
            (num_unique_affs / max(num_unique_affs, 15)) * 0.2
        )

        return {
            "total_objects": total_objects,
            "diversity_score": min(diversity_score, 1.0),
            "category_diversity": {
                "num_categories": num_categories,
                "entropy": category_entropy,
                "distribution": self.category_counts,
            },
            "attribute_diversity": {
                "num_unique": num_unique_attrs,
                "entropy": attr_entropy,
                "top_attributes": sorted(
                    self.attribute_counts.items(),
                    key=lambda x: x[1],
                    reverse=True
                )[:10],
            },
            "affordance_diversity": {
                "num_unique": num_unique_affs,
                "entropy": aff_entropy,
                "top_affordances": sorted(
                    self.affordance_counts.items(),
                    key=lambda x: x[1],
                    reverse=True
                )[:10],
            },
        }

    def _calculate_entropy(self, counts: Sequence[int]) -> float:
        """Calculate Shannon entropy for a distribution."""
        total = sum(counts)
        if total == 0:
            return 0.0

        import math
        entropy = 0.0
        for count in counts:
            if count > 0:
                p = count / total
                entropy -= p * math.log2(p)
        return entropy

    def suggest_diversity_improvements(self) -> List[str]:
        """Suggest ways to improve diversity."""
        suggestions = []

        # Check category balance
        if self.category_counts:
            max_count = max(self.category_counts.values())
            min_count = min(self.category_counts.values())
            if max_count > min_count * 3:
                suggestions.append("Category distribution is imbalanced. Consider generating more objects from underrepresented categories.")

        # Check attribute variety
        if len(self.attribute_counts) < 10:
            suggestions.append("Limited attribute variety. Consider adding more diverse object properties (colors, materials, states).")

        # Check affordance variety
        if len(self.affordance_counts) < 5:
            suggestions.append("Limited action variety. Consider including objects with different types of interactions.")

        return suggestions
