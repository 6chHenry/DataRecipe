from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional

from pipeline import build_task_case
from src.data_scale_up.object_discovery_agent import ObjectDiscoveryAgent


def slugify(text: str, default: str = "task") -> str:
    """Make a filesystem-safe slug from text."""
    if not text:
        return default
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    return slug or default


def load_scenarios(path: str) -> List[Mapping[str, Any]]:
    """Load scenarios from JSONL or JSON file.

    - JSONL: one scenario per line
    - JSON: an array of scenarios
    """
    with open(path, "r", encoding="utf-8") as f:
        content = f.read().strip()
    if not content:
        return []
    if content.lstrip().startswith("["):
        return json.loads(content)
    # assume JSONL
    scenarios: List[Mapping[str, Any]] = []
    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        scenarios.append(json.loads(line))
    return scenarios


def build_objects(entry: Mapping[str, Any], agent: ObjectDiscoveryAgent) -> List[Any]:
    # 1) explicit structured objects
    if "objects" in entry and isinstance(entry["objects"], Iterable):
        result = agent.from_dicts(entry["objects"])
        if result.rejected:
            print(f"[WARN] Rejected {len(result.rejected)} entries for task {entry.get('task_name','')}" )
        return result.objects

    # 2) text spans list
    if "objects_text" in entry and isinstance(entry["objects_text"], Iterable):
        return agent.from_text_spans(entry["objects_text"])

    # 3) LLM discovery
    prompt = entry.get("object_prompt") or entry.get("task_prompt") or entry.get("prompt")
    if not prompt:
        return []
    num_objects = int(entry.get("discover_num_objects", 4))
    temperature = float(entry.get("discover_temperature", 0.6))
    top_p = float(entry.get("discover_top_p", 0.9))
    result = agent.discover_with_llm(prompt=prompt, num_objects=num_objects, temperature=temperature, top_p=top_p)
    if result.rejected:
        print(f"[WARN] Rejected {len(result.rejected)} LLM items for task {entry.get('task_name','')}")
    return result.objects


def save_task(task: Any, out_dir: str, task_name: str, task_id: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    slug = slugify(task_name or task_id or "task")
    filename = f"{slug}.json" if not task_id else f"{slug}_{task_id}.json"
    path = os.path.join(out_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(task.to_dict(), ensure_ascii=False, indent=2))
    return path


def run_batch(args: argparse.Namespace) -> None:
    scenarios = load_scenarios(args.scenarios_file)
    if not scenarios:
        print(f"[WARN] No scenarios found in {args.scenarios_file}")
        return

    agent = ObjectDiscoveryAgent()
    success = 0
    for idx, entry in enumerate(scenarios, start=1):
        task_id = str(entry.get("task_id") or f"T{idx:03d}")
        task_name = str(entry.get("task_name") or entry.get("title") or f"Task-{idx}")

        objects = build_objects(entry, agent)
        if not objects:
            print(f"[WARN] Skip task '{task_name}' (no objects found)")
            continue

        logic_kwargs: Dict[str, Any] = {
            "use_api": bool(entry.get("use_api", args.use_api)),
            "use_qwen_api_graph": bool(entry.get("use_qwen_api_graph", args.use_qwen_api_graph)),
            "qwen_temperature": float(entry.get("qwen_temperature", args.qwen_temperature)),
            "qwen_top_p": float(entry.get("qwen_top_p", args.qwen_top_p)),
            "micro_first": bool(entry.get("micro_first", args.micro_first)),
            "micro_pool_path": entry.get("micro_pool_path", args.micro_pool_path),
            "micro_group_size": int(entry.get("micro_group_size", args.micro_group_size)),
            "micro_groups_per_object": int(entry.get("micro_groups_per_object", args.micro_groups_per_object)),
            "micro_min_confidence": float(entry.get("micro_min_confidence", args.micro_min_confidence)),
        }

        task_case = build_task_case(
            objects=objects,
            task_id=task_id,
            task_name=task_name,
            correlations=None,
            model=None,
            **logic_kwargs,
        )

        out_path = save_task(task_case, args.output_dir, task_name=task_name, task_id=task_id)
        print(f"[OK] {task_name} -> {out_path}")
        success += 1

    print(f"[DONE] {success}/{len(scenarios)} tasks processed. Output dir: {args.output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch run causal graph pipeline for multiple scenarios.")
    parser.add_argument("--scenarios_file", required=True, help="Path to scenarios JSON/JSONL file")
    parser.add_argument("--output_dir", default="output/batch", help="Directory to save task JSON files")
    parser.add_argument("--use_api", action="store_true", help="Use OpenAI-compatible API (env may map Qwen keys)")
    parser.add_argument("--use_qwen_api_graph", action="store_true", help="Use Qwen one-shot graph when available")
    parser.add_argument("--micro_first", action="store_true", help="Try micro-graph workflow first")
    parser.add_argument("--qwen_temperature", type=float, default=0.4)
    parser.add_argument("--qwen_top_p", type=float, default=0.9)
    parser.add_argument("--micro_pool_path", type=str, default="database/micro_graphs.json")
    parser.add_argument("--micro_group_size", type=int, default=3)
    parser.add_argument("--micro_groups_per_object", type=int, default=5)
    parser.add_argument("--micro_min_confidence", type=float, default=0.4)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_batch(args)
