from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

import requests

logger = logging.getLogger(__name__)

if TYPE_CHECKING:  # pragma: no cover
    from src.datastructure.causal_object import CausalObject


class QwenAPIError(RuntimeError):
    """Raised when the Qwen API call fails."""


def call_qwen_chat(
    messages: List[Dict[str, str]],
    *,
    temperature: float = 0.4,
    top_p: float = 0.9,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    model: Optional[str] = None,
    timeout: int = 90,
) -> str:
    """Call the Qwen (DashScope) chat completion API.

    Args:
        messages: Chat history payload.
        temperature: Sampling temperature.
        top_p: Nucleus sampling probability mass.
        api_key: Optional explicit API key (defaults to env vars).
        api_base: Optional base URL; defaults to DashScope's OpenAI-compatible endpoint.
        model: Optional model override (defaults to env vars).
        timeout: Request timeout seconds.

    Returns:
        The assistant message content returned by the API.

    Raises:
        QwenAPIError: When credentials are missing or the API response
            indicates an error.
    """

    # Priority: explicit args > env vars
    resolved_key = api_key or os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY") or os.getenv("MODELSCOPE_API_KEY") or os.getenv("SILICONFLOW_API_KEY")
    if not resolved_key:
        raise QwenAPIError("QWEN_API_KEY/DASHSCOPE_API_KEY/MODELSCOPE_API_KEY/SILICONFLOW_API_KEY is not configured.")

    # Auto-detect API provider and set defaults
    if os.getenv("SILICONFLOW_API_KEY") and not api_base and not os.getenv("QWEN_API_BASE"):
        # SiliconFlow mode
        resolved_base = (api_base or os.getenv("SILICONFLOW_API_BASE") or "https://api.siliconflow.cn/v1").rstrip("/")
        resolved_model = model or os.getenv("SILICONFLOW_MODEL") or "Qwen/Qwen2.5-7B-Instruct"
    elif os.getenv("MODELSCOPE_API_KEY") and not api_base and not os.getenv("QWEN_API_BASE"):
        # ModelScope mode
        resolved_base = (api_base or os.getenv("MODELSCOPE_API_BASE") or "https://api-inference.modelscope.cn/v1").rstrip("/")
        resolved_model = model or os.getenv("MODELSCOPE_MODEL") or "Qwen/Qwen2.5-7B-Instruct"
    else:
        # DashScope/Qwen mode (default)
        resolved_base = (api_base or os.getenv("QWEN_API_BASE") or "https://dashscope.aliyuncs.com/compatible-mode/v1").rstrip("/")
        resolved_model = model or os.getenv("QWEN_MODEL") or "qwen-max-2025-01-25"

    payload: Dict[str, Any] = {
        "model": resolved_model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
    }
    headers = {
        "Authorization": f"Bearer {resolved_key}",
        "Content-Type": "application/json",
    }

    try:
        response = requests.post(
            f"{resolved_base}/chat/completions",
            headers=headers,
            json=payload,
            timeout=timeout,
        )
        # Debug: print error details for 4xx/5xx responses
        if not response.ok:
            print(f"[DEBUG] API Error {response.status_code}: {response.text[:500]}")
            print(f"[DEBUG] Request model: {resolved_model}")
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as exc:
        raise QwenAPIError(f"Qwen API request failed: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise QwenAPIError("Invalid JSON returned by Qwen API.") from exc

    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise QwenAPIError("Unexpected Qwen API response structure.") from exc


def _extract_edges_from_content(content: str) -> List[Tuple[str, str]]:
    """Parse Qwen response content into a list of (parent, child) tuples."""
    if not content:
        return []
    payload: Any = None
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}|\[.*\]", content, re.DOTALL)
        if match:
            try:
                payload = json.loads(match.group(0))
            except json.JSONDecodeError:
                payload = None

    edges: List[Tuple[str, str]] = []
    candidates = None
    if isinstance(payload, dict):
        candidates = payload.get("edges") or payload.get("causal_pairs")
    elif isinstance(payload, list):
        candidates = payload

    if not isinstance(candidates, list):
        return edges

    for item in candidates:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            parent, child = item
            if isinstance(parent, str) and isinstance(child, str):
                edges.append((parent, child))
    return edges


def generate_causal_graph_with_qwen(
    objects: List["CausalObject"],
    *,
    temperature: float = 0.4,
    top_p: float = 0.9,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    model: Optional[str] = None,
    timeout: int = 90,
) -> Dict[str, List[str]]:
    """Call Qwen API once to propose a causal graph for the given objects.

    The API is asked to output JSON shaped as {"edges": [["parent", "child"], ...]}.
    Only edges between provided nodes are retained; self-loops are dropped.
    Existing edges on the objects are preserved.
    """
    if not objects:
        return {}

    node_set = set()
    existing_edges: List[Tuple[str, str]] = []
    object_summaries: List[str] = []

    for obj in objects:
        obj_nodes = obj.get_all_nodes()
        node_set.update(obj_nodes)
        for parent, children in obj.logic_graph.items():
            for child in children:
                existing_edges.append((parent, child))
        object_summaries.append(
            f"- {obj.name or obj.category}: attributes={obj.attributes}, affordance={obj.affordance}"
        )

    node_list = sorted(node_set)
    messages = [
        {
            "role": "system",
            "content": (
                "You generate compact causal graphs. "
                "Use only the provided nodes. "
                "Return JSON with an 'edges' field that is a list of [parent, child]. "
                "Avoid self loops and cycles when possible; keep edges plausible and concise."
            ),
        },
        {
            "role": "user",
            "content": (
                "Nodes:\n"
                + "\n".join(f"- {n}" for n in node_list)
                + "\n\nObjects:\n"
                + "\n".join(object_summaries)
                + "\n\nExisting edges (keep these):\n"
                + ("\n".join(f"- {u} -> {v}" for u, v in existing_edges) if existing_edges else "- none")
                + "\n\nReturn JSON like {\"edges\": [[\"parent\", \"child\"]]} using only the listed nodes."
            ),
        },
    ]

    content = call_qwen_chat(
        messages,
        temperature=temperature,
        top_p=top_p,
        api_key=api_key,
        api_base=api_base,
        model=model,
        timeout=timeout,
    )

    edges = existing_edges + _extract_edges_from_content(content)
    graph: Dict[str, List[str]] = {n: [] for n in node_list}
    for parent, child in edges:
        if parent == child:
            continue
        if parent not in graph or child not in graph:
            continue
        if child not in graph[parent]:
            graph[parent].append(child)
    return graph
