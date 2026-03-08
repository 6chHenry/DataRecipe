from __future__ import annotations

"""
Quick helper to visualize a logic_graph from a TaskCase JSON.

- Reads task JSON (default: output/task_case.json)
- Always writes a Graphviz DOT file.
- If matplotlib is installed, also renders a PNG.

Usage (from repo root):
    python visualize_logic_graph.py --task_json output/task_case.json --png output/logic_graph.png --dot output/logic_graph.dot

If matplotlib is missing, install optionally:
    python -m pip install matplotlib
"""

import argparse
import json
import os
import sys
from typing import Dict, List

try:
    import matplotlib.pyplot as plt  # type: ignore
    import networkx as nx  # type: ignore
except Exception:  # noqa: BLE001
    plt = None
    nx = None


def load_logic_graph(path: str) -> Dict[str, List[str]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    graph = data.get("logic_graph", {}) or {}
    if not isinstance(graph, dict):
        raise ValueError("logic_graph is not a dict in the provided file")
    return {k: list(v) for k, v in graph.items() if isinstance(v, list)}


def write_dot(graph: Dict[str, List[str]], dot_path: str) -> None:
    lines = ["digraph logic {", "  rankdir=LR;"]
    for src, targets in graph.items():
        if not targets:
            lines.append(f'  "{src}";')
        for tgt in targets:
            lines.append(f'  "{src}" -> "{tgt}";')
    lines.append("}")
    os.makedirs(os.path.dirname(dot_path), exist_ok=True)
    with open(dot_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def render_png(graph: Dict[str, List[str]], png_path: str) -> None:
    if plt is None or nx is None:
        raise RuntimeError("matplotlib/networkx not available; cannot render PNG")
    G = nx.DiGraph()
    for src, targets in graph.items():
        if not targets:
            G.add_node(src)
        for tgt in targets:
            G.add_edge(src, tgt)
    pos = nx.spring_layout(G, seed=42)
    plt.figure(figsize=(10, 6))
    nx.draw_networkx_nodes(G, pos, node_color="#d0e1ff", edgecolors="#2b4c7e", linewidths=1.2)
    nx.draw_networkx_labels(G, pos, font_size=8)
    nx.draw_networkx_edges(G, pos, arrows=True, arrowstyle="->", arrowsize=12, edge_color="#555")
    plt.axis("off")
    os.makedirs(os.path.dirname(png_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(png_path, dpi=200)
    plt.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Visualize logic_graph to DOT (always) and PNG (if matplotlib available)")
    parser.add_argument("--task_json", type=str, default="output/task_case.json", help="Path to TaskCase JSON")
    parser.add_argument("--dot", type=str, default="output/logic_graph.dot", help="Where to write DOT file")
    parser.add_argument("--png", type=str, default="output/logic_graph.png", help="Where to write PNG (if possible)")
    args = parser.parse_args()

    try:
        graph = load_logic_graph(args.task_json)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] Failed to load logic_graph: {exc}", file=sys.stderr)
        return 1

    write_dot(graph, args.dot)
    print(f"[OK] DOT saved to {os.path.abspath(args.dot)}")

    try:
        render_png(graph, args.png)
        print(f"[OK] PNG saved to {os.path.abspath(args.png)}")
    except Exception as exc:  # noqa: BLE001
        print(f"[INFO] PNG not generated: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
