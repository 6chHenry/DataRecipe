#!/usr/bin/env bash
set -euo pipefail

# === User-configurable parameters ===
# Edit the variables below, then run:  bash run_agent.sh

# === Object source (choose ONE of the two) ===
# 1) Fully automatic via LLM/Qwen (preferred for end-to-end): set AUTO_DISCOVER=true and provide OBJECT_PROMPT
: "${AUTO_DISCOVER:=true}"
: "${OBJECT_PROMPT:=Generate kitchen and dining related tools and foods}"
: "${DISCOVER_NUM_OBJECTS:=4}"
: "${DISCOVER_TEMPERATURE:=0.6}"
: "${DISCOVER_TOP_P:=0.9}"

# 2) Structured JSON fallback: array of objects with keys category/name/attributes/affordances/logic_graph
OBJECTS_JSON=${OBJECTS_JSON:-'[
    {"category": "apple", "name": "apple", "attributes": ["fresh"], "affordances": ["eat"]}
]'}

# 3) Auto-discovery from a raw text file (one object hint per line); set to non-empty path to enable
# Example file contents:
#   apple fresh juicy
#   orange peelable ripe
OBJECTS_TEXT_FILE=${OBJECTS_TEXT_FILE:-""}  # e.g., data/raw_objects.txt

# Task metadata
TASK_ID=${TASK_ID:-"T001"}
TASK_NAME=${TASK_NAME:-"DemoTask"}

# Strategy toggles
USE_QWEN_API_GRAPH=${USE_QWEN_API_GRAPH:-true}     # set false to skip Qwen API
MICRO_FIRST=${MICRO_FIRST:-true}                    # try micro-graph workflow when Qwen fails or is disabled
USE_API=${USE_API:-true}                            # set true if you have an OpenAI-compatible endpoint configured

# Qwen API sampling params
QWEN_TEMPERATURE=${QWEN_TEMPERATURE:-0.4}
QWEN_TOP_P=${QWEN_TOP_P:-0.9}

# Micro-graph params
MICRO_GROUP_SIZE=${MICRO_GROUP_SIZE:-3}
MICRO_GROUPS_PER_OBJECT=${MICRO_GROUPS_PER_OBJECT:-5}
MICRO_MIN_CONFIDENCE=${MICRO_MIN_CONFIDENCE:-0.4}
MICRO_POOL_PATH=${MICRO_POOL_PATH:-"database/micro_graphs.json"}

# Where to store final TaskCase JSON (set empty to disable file output)
OUTPUT_PATH=${OUTPUT_PATH:-"output/task_case.json"}

# Optional: override Python executable
PYTHON_BIN=${PYTHON_BIN:-"python"}

# === Do not edit below unless you know what you're doing ===
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

export PYTHONPATH="$SCRIPT_DIR:${PYTHONPATH:-}"

# If AUTO_DISCOVER is requested but no Qwen key is set, fall back to JSON/text modes
if [ "${AUTO_DISCOVER}" = "true" ] && [ -z "${QWEN_API_KEY:-}" ] && [ -z "${DASHSCOPE_API_KEY:-}" ]; then
    echo "[INFO] AUTO_DISCOVER=true but QWEN_API_KEY/DASHSCOPE_API_KEY not set; falling back to OBJECTS_JSON/OBJECTS_TEXT_FILE" >&2
    AUTO_DISCOVER=false
fi

# If API mode is requested, allow using QWEN/DASHSCOPE envs as OpenAI-compatible fallback
if [ "${USE_API}" = "true" ]; then
    # Map Qwen keys to generic CAUSAL_LLM_* if not already set
    if [ -z "${CAUSAL_LLM_API_KEY:-}" ]; then
        export CAUSAL_LLM_API_KEY="${OPENAI_API_KEY:-${AZURE_OPENAI_API_KEY:-${CAUSAL_LLM_API_KEY:-${QWEN_API_KEY:-${DASHSCOPE_API_KEY:-}}}}}"
    fi
    if [ -z "${CAUSAL_LLM_API_BASE:-}" ]; then
        export CAUSAL_LLM_API_BASE="${QWEN_API_BASE:-https://dashscope.aliyuncs.com/compatible-mode/v1}"
    fi
    if [ -z "${CAUSAL_LLM_MODEL:-}" ]; then
        export CAUSAL_LLM_MODEL="${QWEN_MODEL:-qwen-max-2025-01-25}"
    fi

    # If still missing any API key, disable USE_API to avoid noisy warnings
    if [ -z "${CAUSAL_LLM_API_KEY:-}" ]; then
        echo "[INFO] USE_API=true but no API key found (OPENAI_/AZURE_/CAUSAL_LLM_/QWEN_/DASHSCOPE_); disabling USE_API" >&2
        USE_API=false
    fi
fi

# Export config so the Python block sees the resolved defaults/overrides
export AUTO_DISCOVER OBJECT_PROMPT DISCOVER_NUM_OBJECTS DISCOVER_TEMPERATURE DISCOVER_TOP_P
export OBJECTS_JSON OBJECTS_TEXT_FILE TASK_ID TASK_NAME
export USE_QWEN_API_GRAPH MICRO_FIRST USE_API
export QWEN_TEMPERATURE QWEN_TOP_P
export MICRO_GROUP_SIZE MICRO_GROUPS_PER_OBJECT MICRO_MIN_CONFIDENCE MICRO_POOL_PATH
export OUTPUT_PATH PYTHON_BIN

"$PYTHON_BIN" - <<'PY'
import json
import os
import sys

from pipeline import build_task_case
from src.data_scale_up.object_discovery_agent import ObjectDiscoveryAgent

# Read configuration from environment variables (injected by the shell script)
OBJECTS_JSON = os.environ.get("OBJECTS_JSON", "[]")
OBJECTS_TEXT_FILE = os.environ.get("OBJECTS_TEXT_FILE", "").strip()
AUTO_DISCOVER = os.environ.get("AUTO_DISCOVER", "false").lower() == "true"
OBJECT_PROMPT = os.environ.get("OBJECT_PROMPT", "Suggest relevant objects for the task")
DISCOVER_NUM_OBJECTS = int(os.environ.get("DISCOVER_NUM_OBJECTS", 4))
DISCOVER_TEMPERATURE = float(os.environ.get("DISCOVER_TEMPERATURE", 0.6))
DISCOVER_TOP_P = float(os.environ.get("DISCOVER_TOP_P", 0.9))
TASK_ID = os.environ.get("TASK_ID", "T001")
TASK_NAME = os.environ.get("TASK_NAME", "DemoTask")
USE_QWEN_API_GRAPH = os.environ.get("USE_QWEN_API_GRAPH", "false").lower() == "true"
MICRO_FIRST = os.environ.get("MICRO_FIRST", "false").lower() == "true"
USE_API = os.environ.get("USE_API", "false").lower() == "true"
QWEN_TEMPERATURE = float(os.environ.get("QWEN_TEMPERATURE", 0.4))
QWEN_TOP_P = float(os.environ.get("QWEN_TOP_P", 0.9))
MICRO_GROUP_SIZE = int(os.environ.get("MICRO_GROUP_SIZE", 3))
MICRO_GROUPS_PER_OBJECT = int(os.environ.get("MICRO_GROUPS_PER_OBJECT", 5))
MICRO_MIN_CONFIDENCE = float(os.environ.get("MICRO_MIN_CONFIDENCE", 0.4))
MICRO_POOL_PATH = os.environ.get("MICRO_POOL_PATH", "database/micro_graphs.json")
OUTPUT_PATH = os.environ.get("OUTPUT_PATH", "output/task_case.json")

od_agent = ObjectDiscoveryAgent()

raw_entries = []
if AUTO_DISCOVER:
    result = od_agent.discover_with_llm(
        prompt=OBJECT_PROMPT,
        num_objects=DISCOVER_NUM_OBJECTS,
        temperature=DISCOVER_TEMPERATURE,
        top_p=DISCOVER_TOP_P,
    )
elif OBJECTS_TEXT_FILE:
    if not os.path.exists(OBJECTS_TEXT_FILE):
        print(f"OBJECTS_TEXT_FILE not found: {OBJECTS_TEXT_FILE}", file=sys.stderr)
        sys.exit(1)
    with open(OBJECTS_TEXT_FILE, "r", encoding="utf-8") as f:
        spans = [line.strip() for line in f.readlines() if line.strip()]
    objects = od_agent.from_text_spans(spans)
    result = type("Tmp", (), {"objects": objects, "rejected": []})()
else:
    try:
        raw_entries = json.loads(OBJECTS_JSON)
    except json.JSONDecodeError as exc:
        print(f"Failed to parse OBJECTS_JSON: {exc}", file=sys.stderr)
        sys.exit(1)
    result = od_agent.from_dicts(raw_entries)
if result.rejected:
    print(f"WARNING: Rejected entries: {result.rejected}", file=sys.stderr)

objects = result.objects
if not objects:
    print("No valid objects provided; exiting.", file=sys.stderr)
    sys.exit(1)

task = build_task_case(
    objects=objects,
    task_id=TASK_ID,
    task_name=TASK_NAME,
    correlations=None,
    model=None,               # keep None to avoid loading local transformers models
    use_api=USE_API,
    use_qwen_api_graph=USE_QWEN_API_GRAPH,
    qwen_temperature=QWEN_TEMPERATURE,
    qwen_top_p=QWEN_TOP_P,
    micro_first=MICRO_FIRST,
    micro_pool_path=MICRO_POOL_PATH,
    micro_group_size=MICRO_GROUP_SIZE,
    micro_groups_per_object=MICRO_GROUPS_PER_OBJECT,
    micro_min_confidence=MICRO_MIN_CONFIDENCE,
)
task_json = json.dumps(task.to_dict(), ensure_ascii=False, indent=2)
if OUTPUT_PATH:
    out_path = os.path.abspath(OUTPUT_PATH)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(task_json)
    print(f"Saved TaskCase to {out_path}")
else:
    print(task_json)
PY
