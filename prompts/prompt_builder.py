import json
import os
from typing import List, Dict
import re


_TEMPLATES: Dict[str, Dict] = {}
_TEMPLATES_PATH: str = os.path.join(os.path.dirname(__file__), "prompts.json")
_TEMPLATES_MTIME: float = 0.0


def _load_templates() -> Dict[str, Dict]:
	global _TEMPLATES, _TEMPLATES_MTIME
	# Always validate file existence and parse; do not silently fallback
	if not os.path.exists(_TEMPLATES_PATH):
		raise RuntimeError(f"Prompt templates file not found: {_TEMPLATES_PATH}")

	try:
		mtime = os.path.getmtime(_TEMPLATES_PATH)
	except Exception as e:
		raise RuntimeError(f"Unable to stat prompts.json: {e}")

	if _TEMPLATES and mtime == _TEMPLATES_MTIME:
		return _TEMPLATES

	try:
		with open(_TEMPLATES_PATH, "r", encoding="utf-8") as f:
			data = json.load(f)
			if not isinstance(data, dict):
				raise RuntimeError("prompts.json must contain a top-level JSON object")
			_TEMPLATES = data
			_TEMPLATES_MTIME = mtime
	except Exception as e:
		raise RuntimeError(f"Failed to load prompts.json: {e}")
	return _TEMPLATES


def _escape_literal_braces(template: str, preserve_keys: List[str]) -> str:
	"""Escape all braces except placeholders in preserve_keys.

	This prevents str.format from treating JSON examples like {"causal_pairs": ...}
	as format fields.
	"""

	def replacer(match: re.Match) -> str:
		text = match.group(0)
		if text.startswith("{"):
			inner = text[1:-1]
			if inner in preserve_keys:
				return text  # keep placeholder
		return text.replace("{", "{{").replace("}", "}}")

	# First escape braces globally
	escaped = template.replace("{", "{{").replace("}", "}}")
	# Then unescape the preserved placeholders back to single braces
	for key in preserve_keys:
		escaped = escaped.replace(f"{{{{{key}}}}}", f"{{{key}}}")
	return escaped


def reload_prompt_templates() -> None:
	global _TEMPLATES, _TEMPLATES_MTIME
	_TEMPLATES = {}
	_TEMPLATES_MTIME = 0.0


def _require_template(section: str, name: str) -> Dict[str, str]:
	templates = _load_templates()
	sec = templates.get(section)
	if not isinstance(sec, dict):
		raise RuntimeError(f"Missing section '{section}' in prompts.json")
	t = sec.get(name)
	if not isinstance(t, dict):
		raise RuntimeError(f"Missing template '{section}.{name}' in prompts.json")
	system_tpl = t.get("system")
	user_tpl = t.get("user")
	if not isinstance(system_tpl, str) or not system_tpl.strip():
		raise RuntimeError(f"Missing field 'system' for template '{section}.{name}'")
	if not isinstance(user_tpl, str) or not user_tpl.strip():
		raise RuntimeError(f"Missing field 'user' for template '{section}.{name}'")
	return {"system": system_tpl, "user": user_tpl}


def build_zero_degree_messages(
	node: str,
	candidates: List[str],
	correlation_evidence: str = "",
) -> List[Dict[str, str]]:
	t = _require_template("causal_discovery", "zero_degree")
	system_tpl = t["system"]
	user_tpl = _escape_literal_braces(t["user"], preserve_keys=["node", "candidate_list", "correlation_evidence"])
	candidate_list = ", ".join([f'"{c}"' for c in candidates])
	return [
		{"role": "system", "content": system_tpl},
		{
			"role": "user",
			"content": user_tpl.format(
				node=node,
				candidate_list=candidate_list,
				correlation_evidence=correlation_evidence or "",
			),
		},
	]


def build_expansion_messages(
	node: str,
	candidates: List[str],
	correlation_evidence: str = "",
) -> List[Dict[str, str]]:
	t = _require_template("causal_discovery", "expansion")
	system_tpl = t["system"]
	user_tpl = _escape_literal_braces(t["user"], preserve_keys=["node", "candidate_list", "correlation_evidence"])
	candidate_list = ", ".join([f'"{c}"' for c in candidates])
	return [
		{"role": "system", "content": system_tpl},
		{
			"role": "user",
			"content": user_tpl.format(
				node=node,
				candidate_list=candidate_list,
				correlation_evidence=correlation_evidence or "",
			),
		},
	]


def build_task_messages(graph_text: str) -> List[Dict[str, str]]:
	t = _require_template("text_generation", "task")
	system_tpl = t["system"]
	user_tpl = t["user"]
	return [
		{"role": "system", "content": system_tpl},
		{"role": "user", "content": user_tpl.format(graph_text=graph_text)},
	]


def build_emergency_messages(graph_text: str, flip_text: str, task_text: str = "") -> List[Dict[str, str]]:
	t = _require_template("text_generation", "emergency")
	system_tpl = t["system"]
	user_tpl = t["user"]
	task_text_opt = f"任务描述：{task_text}\n\n" if task_text else ""
	return [
		{"role": "system", "content": system_tpl},
		{
			"role": "user",
			"content": user_tpl.format(
				graph_text=graph_text, flip_text=flip_text, task_text_opt=task_text_opt
			),
		},
	]


def build_recovery_messages(graph_text: str, flip_text: str, emergency_text: str) -> List[Dict[str, str]]:
	t = _require_template("text_generation", "recovery")
	system_tpl = t["system"]
	user_tpl = t["user"]
	return [
		{"role": "system", "content": system_tpl},
		{
			"role": "user",
			"content": user_tpl.format(
				graph_text=graph_text, flip_text=flip_text, emergency_text=emergency_text
			),
		},
	]


def build_micro_graph_messages(nodes: List[str], node_context: List[str]) -> List[Dict[str, str]]:
	t = _require_template("micro_graph", "generate")
	system_tpl = t["system"]
	user_tpl = t["user"]
	node_list = ", ".join([f'"{n}"' for n in nodes])
	node_context_str = "\n".join(node_context)
	return [
		{"role": "system", "content": system_tpl},
		{
			"role": "user",
			"content": user_tpl.format(node_list=node_list, node_context=node_context_str),
		},
	]


# ===== New prompt builders for robot recording =====

def build_object_discovery_messages(task_scene: str, num_objects: int) -> List[Dict[str, str]]:
	"""Build messages for object discovery with robot recording constraints."""
	t = _require_template("object_discovery", "system")
	system_tpl = t.get("system", _require_template("object_discovery", "system")["system"])
	# Try to get user template from object_discovery section
	try:
		t_user = _require_template("object_discovery", "user")
		user_tpl = t_user["user"]
	except RuntimeError:
		# Fallback to system template's user field
		user_tpl = t.get("user", _require_template("object_discovery", "system")["user"])

	return [
		{"role": "system", "content": system_tpl},
		{"role": "user", "content": user_tpl.format(task_scene=task_scene, num_objects=num_objects)},
	]


def build_object_review_messages(object_list: List[Dict], task_scene: str) -> List[Dict[str, str]]:
	"""Build messages for object review."""
	t = _require_template("object_review", "system")
	system_tpl = t["system"]
	try:
		user_tpl = _require_template("object_review", "user")["user"]
	except RuntimeError:
		user_tpl = t.get("user", "")

	object_list_str = json.dumps(object_list, ensure_ascii=False, indent=2)
	return [
		{"role": "system", "content": system_tpl},
		{"role": "user", "content": user_tpl.format(object_list=object_list_str, task_scene=task_scene)},
	]


def build_graph_review_messages(object_list: List[Dict], edge_list: List[tuple]) -> List[Dict[str, str]]:
	"""Build messages for causal graph review."""
	t = _require_template("graph_review", "system")
	system_tpl = t["system"]
	try:
		user_tpl = _require_template("graph_review", "user")["user"]
	except RuntimeError:
		user_tpl = t.get("user", "")

	object_list_str = json.dumps(object_list, ensure_ascii=False, indent=2)
	edge_list_str = json.dumps([[u, v] for u, v in edge_list], ensure_ascii=False, indent=2)
	return [
		{"role": "system", "content": system_tpl},
		{"role": "user", "content": user_tpl.format(object_list=object_list_str, edge_list=edge_list_str)},
	]


def build_task_review_messages(task_scene: str, task_description: str, object_list: List[Dict]) -> List[Dict[str, str]]:
	"""Build messages for task review."""
	t = _require_template("task_review", "system")
	system_tpl = t["system"]
	try:
		user_tpl = _require_template("task_review", "user")["user"]
	except RuntimeError:
		user_tpl = t.get("user", "")

	object_list_str = json.dumps(object_list, ensure_ascii=False, indent=2)
	return [
		{"role": "system", "content": system_tpl},
		{"role": "user", "content": user_tpl.format(
			task_scene=task_scene,
			task_description=task_description,
			object_list=object_list_str
		)},
	]


def build_diversity_planning_messages(task_scene: str, num_variants: int, num_objects: int) -> List[Dict[str, str]]:
	"""Build messages for diversity planning."""
	t = _require_template("diversity_planning", "system")
	system_tpl = t["system"]
	try:
		user_tpl = _require_template("diversity_planning", "user")["user"]
	except RuntimeError:
		user_tpl = t.get("user", "")

	return [
		{"role": "system", "content": system_tpl},
		{"role": "user", "content": user_tpl.format(
			task_scene=task_scene,
			num_variants=num_variants,
			num_objects=num_objects
		)},
	]
