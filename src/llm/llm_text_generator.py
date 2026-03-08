from __future__ import annotations

import os
import json
from typing import Dict, List, Optional, Tuple, Set, Any

from src.llm.llm_query import llm_chat_messages, CausalLLM
from prompts.prompt_builder import (
    build_task_messages,
    build_emergency_messages,
    build_recovery_messages,
)


def _prime_causal_env_from_qwen() -> None:
    """If generic CAUSAL_LLM_* envs are unset, borrow QWEN_* defaults.

    This lets text generation reuse the same Qwen API credentials without
    requiring users to duplicate environment variables manually.
    """

    qwen_key = os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
    if qwen_key and not os.getenv("CAUSAL_LLM_API_KEY"):
        os.environ["CAUSAL_LLM_API_KEY"] = qwen_key

    if not os.getenv("CAUSAL_LLM_API_BASE"):
        base = os.getenv("QWEN_API_BASE") or "https://dashscope.aliyuncs.com/compatible-mode/v1"
        os.environ["CAUSAL_LLM_API_BASE"] = base

    if not os.getenv("CAUSAL_LLM_MODEL"):
        model = os.getenv("QWEN_MODEL") or "qwen-max-2025-01-25"
        os.environ["CAUSAL_LLM_MODEL"] = model


def _collect_nodes_edges(logic_graph: Dict[str, List[str]]) -> Tuple[Set[str], List[Tuple[str, str]]]:
    nodes: Set[str] = set()
    edges: List[Tuple[str, str]] = []
    for u, vs in logic_graph.items():
        nodes.add(u)
        for v in vs:
            nodes.add(v)
            edges.append((u, v))
    return nodes, edges

def _format_graph_for_prompt(logic_graph: Dict[str, List[str]]) -> str:
    lines = []
    for u, vs in logic_graph.items():
        for v in vs:
            lines.append(f"{u} -> {v}")
    return "\n".join(lines)


def _build_prompt_messages(logic_graph: Dict[str, List[str]]) -> List[Dict[str, str]]:
    graph_text = _format_graph_for_prompt(logic_graph)
    return build_task_messages(graph_text)


def generate_task_description(
    logic_graph: Dict[str, List[str]],
    client: Optional[CausalLLM] = None,
    use_api: bool = True,
    temperature: Optional[float] = None,
) -> str:
    _prime_causal_env_from_qwen()
    if temperature is None:
        temperature = float(os.getenv("CAUSAL_LLM_TEMPERATURE", "0.7"))
    messages = _build_prompt_messages(logic_graph)
    content = llm_chat_messages(messages=messages, temperature=temperature, client=client, use_api=use_api)
    if content and isinstance(content, str):
        return content.strip().strip("\n")
    # No template fallback: return empty when LLM is unavailable.
    return ""


def generate_from_taskcase(task_case: Any, client: Optional[CausalLLM] = None, use_api: bool = True, temperature: Optional[float] = None) -> str:
    graph = getattr(task_case, "logic_graph", {}) or {}
    return generate_task_description(graph, client=client, use_api=use_api, temperature=temperature)


# ===== Emergency / Recovery generation =====


def _parse_node(node: str) -> Tuple[str, str, str]:
    parts = node.split(".")
    if len(parts) != 3:
        return node, "", ""
    return parts[0], parts[1], parts[2]


def _to_cn_obj(obj: str) -> str:
    # Placeholder if future CN mapping is needed; currently unused without template fallbacks
    return obj


def _default_flip_targets(logic_graph: Dict[str, List[str]]) -> List[str]:
    nodes, edges = _collect_nodes_edges(logic_graph)
    indeg = {n: 0 for n in nodes}
    for u, v in edges:
        indeg[v] += 1
    
    # Helper to check if node is an attribute node
    def is_attribute(n: str) -> bool:
        parts = n.split(".")
        return len(parts) >= 2 and parts[1] == "attribute"
    
    # Prefer attribute nodes with zero in-degree
    attrs_zero = [n for n in nodes if not n.endswith(".attribute.") and is_attribute(n) and indeg.get(n, 0) == 0]
    if attrs_zero:
        return sorted(attrs_zero)
    # Else any attribute node
    attrs = [n for n in nodes if is_attribute(n)]
    if attrs:
        return sorted(attrs)
    # Fallback: choose any zero in-degree node
    zeros = [n for n in nodes if indeg.get(n, 0) == 0]
    if zeros:
        return sorted(zeros)
    return sorted(nodes)


def _build_emergency_only_messages(logic_graph: Dict[str, List[str]], flip_nodes: List[str], task_text: Optional[str]) -> List[Dict[str, str]]:
    graph_text = _format_graph_for_prompt(logic_graph)
    flip_text = "\n".join(flip_nodes)
    return build_emergency_messages(graph_text=graph_text, flip_text=flip_text, task_text=task_text or "")


def _build_recovery_from_emergency_messages(logic_graph: Dict[str, List[str]], emergency_text: str, flip_nodes: List[str]) -> List[Dict[str, str]]:
    graph_text = _format_graph_for_prompt(logic_graph)
    flip_text = "\n".join(flip_nodes)
    return build_recovery_messages(graph_text=graph_text, flip_text=flip_text, emergency_text=emergency_text)


def generate_emergency_recovery(
    logic_graph: Dict[str, List[str]],
    task_text: str,
    flip_nodes: Optional[List[str]] = None,
    client: Optional[CausalLLM] = None,
    use_api: bool = True,
    temperature: Optional[float] = None,
) -> Tuple[str, str]:
    _prime_causal_env_from_qwen()
    if temperature is None:
        temperature = float(os.getenv("CAUSAL_LLM_TEMPERATURE", "0.7"))
    if not flip_nodes or len(flip_nodes) == 0:
        flip_nodes = _default_flip_targets(logic_graph)[:1]

    # 1) Generate emergency (LLM only; no template fallback)
    em_messages = _build_emergency_only_messages(logic_graph, flip_nodes, task_text)
    emergency = llm_chat_messages(messages=em_messages, temperature=temperature, client=client, use_api=use_api)
    emergency = emergency.strip().strip("\n") if isinstance(emergency, str) else ""

    # 2) Generate recovery based on emergency + graph + flipped nodes (LLM only)
    rc_messages = _build_recovery_from_emergency_messages(logic_graph, emergency, flip_nodes)
    recovery = llm_chat_messages(messages=rc_messages, temperature=temperature, client=client, use_api=use_api)
    recovery = recovery.strip().strip("\n") if isinstance(recovery, str) else ""

    return emergency, recovery


def generate_all_texts(
    logic_graph: Dict[str, List[str]],
    client: Optional[CausalLLM] = None,
    use_api: bool = True,
) -> Dict[str, str]:
    _prime_causal_env_from_qwen()
    task = generate_task_description(logic_graph, client=client, use_api=use_api)
    emergency, recovery = generate_emergency_recovery(logic_graph, task, client=client, use_api=use_api)
    return {"task": task, "emergency": emergency, "recovery": recovery}


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Generate a Chinese task description from a logic graph.")
    parser.add_argument("--graph", type=str, default="", help="Logic graph as JSON string or a path to a JSON file.")
    parser.add_argument("--temperature", type=float, default=float(os.getenv("CAUSAL_LLM_TEMPERATURE", "0.7")))
    parser.add_argument("--no_api", action="store_true")
    parser.add_argument("--with_er", action="store_true", help="Also generate emergency and recovery.")
    args = parser.parse_args()

    if args.graph:
        if args.graph.endswith(".json") and os.path.exists(args.graph):
            with open(args.graph, "r", encoding="utf-8") as f:
                graph = json.load(f)
        else:
            graph = json.loads(args.graph)
    else:
        graph = {
            "meat.attribute.hot": ["meat.affordance.eat"],
            "knife.affordance.cut": ["meat.affordance.eat"],
        }

    if args.with_er:
        out = generate_all_texts(graph, client=None, use_api=not args.no_api)
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        text = generate_task_description(graph, client=None, use_api=not args.no_api, temperature=args.temperature)
        print(text)
