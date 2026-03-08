"""
Utility for querying chat LLMs (e.g., Qwen) using preloaded model/tokenizer.

Loading is implemented in `llm_loader.load_model_and_tokenizer`. This module
focuses only on querying.

Example:
	from llm.llm_loader import load_model_and_tokenizer
	from llm.llm_query import CausalLLM, CausalLLMSession

	model, tokenizer = load_model_and_tokenizer("Qwen/Qwen3-4B-Instruct-2507")
	llm = CausalLLM(model=model, tokenizer=tokenizer)

	# Single turn
	print(llm.chat([{ "role": "user", "content": "Give me a short introduction to large language model." }]))

	# Multi-turn with session memory
	session = CausalLLMSession(llm, system_prompt="You are a helpful assistant.")
	session.ask("What is a DAG? Provide a short answer.")
	print(session.ask("Now compare DAG with a tree in one paragraph."))

This uses `tokenizer.apply_chat_template` so it works for chat models that
ship a template in tokenizer config (e.g., Qwen, Llama, etc.).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

# Lazy import to avoid heavy dependencies during modules that don't need local models
def load_model_and_tokenizer(model_name: str):  # type: ignore
	from src.llm import llm_loader  # local import to defer transformers dependency

	return llm_loader.load_model_and_tokenizer(model_name)


logger = logging.getLogger(__name__)


class CausalLLM:
	"""
	Lightweight wrapper around transformers chat models.

	- Loads model/tokenizer once and reuses them for multiple chats.
	- Uses tokenizer.apply_chat_template for proper chat formatting.
	"""

	def __init__(self, model: Any, tokenizer: Any) -> None:
		"""Initialize with preloaded model and tokenizer.

		Args:
			model: A transformers causal LM model (e.g., AutoModelForCausalLM instance)
			tokenizer: Matching tokenizer (e.g., AutoTokenizer instance)
		"""
		self.model = model
		self.tokenizer = tokenizer
		self.model.eval()

	@classmethod
	def from_model_name(cls, model_name: str) -> "CausalLLM":
		"""Convenience constructor that loads via llm_loader."""
		model, tokenizer = load_model_and_tokenizer(model_name)
		return cls(model=model, tokenizer=tokenizer)

	def chat(
		self,
		messages: List[Dict[str, str]],
		max_new_tokens: int = 512,
		temperature: float = 0.7,
		top_p: float = 1.0,
		do_sample: Optional[bool] = None,
		repetition_penalty: Optional[float] = None,
		stop_token_ids: Optional[List[int]] = None,
		return_full_text: bool = False,
	) -> str:
		"""
		Generate a chat completion.

		Args:
			messages: List of {"role": "user|assistant|system", "content": "..."}
			max_new_tokens: Tokens to generate.
			temperature: Sampling temperature; set 0 for greedy.
			top_p: Nucleus sampling probability mass.
			do_sample: If None, inferred from temperature (>0 -> True).
			repetition_penalty: Optional repetition penalty.
			stop_token_ids: Optional extra EOS ids to stop on.
			return_full_text: If True, return prompt + completion; else only completion.

		Returns:
			The generated assistant content string.
		"""
		if do_sample is None:
			do_sample = temperature is not None and temperature > 0

		# Use tokenizer chat template to build input text
		text = self.tokenizer.apply_chat_template(
			messages, tokenize=False, add_generation_prompt=True
		)
		inputs = self.tokenizer([text], return_tensors="pt")
		inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

		eos_token_id = self.tokenizer.eos_token_id
		pad_token_id = self.tokenizer.pad_token_id or eos_token_id
		generation_kwargs: Dict[str, Any] = dict(
			max_new_tokens=max_new_tokens,
			do_sample=do_sample,
			eos_token_id=eos_token_id,
			pad_token_id=pad_token_id,
		)
		# Only include sampling-related args when sampling is enabled to avoid warnings
		if do_sample:
			generation_kwargs["temperature"] = temperature
			generation_kwargs["top_p"] = top_p
		if repetition_penalty is not None:
			generation_kwargs["repetition_penalty"] = repetition_penalty
		if stop_token_ids:
			# Some models support a list of eos_token_id(s)
			generation_kwargs["eos_token_id"] = stop_token_ids

		outputs = self.model.generate(
			**inputs,
			**generation_kwargs,
		)

		if return_full_text:
			decoded = self.tokenizer.decode(outputs[0].tolist(), skip_special_tokens=True)
			return decoded

		# Slice out only the newly generated tokens
		gen_ids = outputs[0][len(inputs["input_ids"][0]) :].tolist()
		content = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
		return content


class CausalLLMSession:
	"""
	Stateful chat session that keeps history as context.

	- Maintains a message list in the same format used by tokenizer.apply_chat_template
	- Optionally truncates to the most recent N rounds to control context length
	"""

	def __init__(
		self,
		llm: CausalLLM,
		system_prompt: Optional[str] = None,
		history: Optional[List[Dict[str, str]]] = None,
		max_rounds: Optional[int] = None,
	) -> None:
		self.llm = llm
		self.max_rounds = max_rounds
		self.messages: List[Dict[str, str]] = []
		if system_prompt:
			self.messages.append({"role": "system", "content": system_prompt})
		if history:
			self.messages.extend(history)

	def _truncate_history(self) -> None:
		"""Keep only the last `max_rounds` user-assistant turns (system preserved)."""
		if not self.max_rounds:
			return
		# Identify index after any leading system message(s)
		start = 0
		while start < len(self.messages) and self.messages[start].get("role") == "system":
			start += 1
		# Count user/assistant pairs from the end
		pairs = 0
		idx = len(self.messages) - 1
		# We consider a pair as (user -> assistant) in order; robustly count backwards
		cut = start
		seen_roles: List[str] = []
		while idx >= start:
			role = self.messages[idx].get("role")
			seen_roles.append(role or "")
			# When we have encountered an assistant followed by a user (backwards), count a pair
			if len(seen_roles) >= 2 and seen_roles[-2:] == ["assistant", "user"]:
				pairs += 1
				if pairs >= (self.max_rounds or 0):
					cut = idx
					break
			idx -= 1
		if cut > start:
			self.messages = self.messages[:start] + self.messages[cut:]

	def get_messages(self) -> List[Dict[str, str]]:
		return list(self.messages)

	def add(self, role: str, content: str) -> None:
		self.messages.append({"role": role, "content": content})
		self._truncate_history()

	def ask(self, user_content: str, **generate_kwargs: Any) -> str:
		"""Append a user turn, generate assistant reply, append it, and return reply."""
		self.add("user", user_content)
		reply = self.llm.chat(self.messages, **generate_kwargs)
		self.add("assistant", reply)
		return reply


def query_llm(
	prompt: str,
	model_name: Optional[str] = "models/Qwen3-8B",
	max_new_tokens: int = 512,
	temperature: float = 0.7,
	top_p: float = 1.0,
	model: Optional[Any] = None,
	tokenizer: Optional[Any] = None,
) -> str:
	"""Convenience function for one-off prompts using a user-only message.

	Either provide (model, tokenizer) or a model_name to be loaded via llm_loader.
	"""
	if model is None or tokenizer is None:
		assert model_name is not None, "model_name must be provided when model/tokenizer are None"
		model, tokenizer = load_model_and_tokenizer(model_name)
	client = CausalLLM(model=model, tokenizer=tokenizer)
	return client.chat([
		{"role": "user", "content": prompt}
	], max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p)


def chat_with_history(
	history: List[Dict[str, str]],
	new_user_message: str,
	model_name: Optional[str] = "models/Qwen3-8B",
	max_new_tokens: int = 512,
	temperature: float = 0.7,
	top_p: float = 1.0,
	model: Optional[Any] = None,
	tokenizer: Optional[Any] = None,
) -> Tuple[str, List[Dict[str, str]]]:
	"""One-off helper to generate with provided history and return updated history.

	Returns (assistant_reply, updated_history)
	"""
	if model is None or tokenizer is None:
		assert model_name is not None, "model_name must be provided when model/tokenizer are None"
		model, tokenizer = load_model_and_tokenizer(model_name)
	client = CausalLLM(model=model, tokenizer=tokenizer)
	messages = list(history) + [{"role": "user", "content": new_user_message}]
	reply = client.chat(messages, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p)
	return reply, messages + [{"role": "assistant", "content": reply}]


def llm_chat_messages(
	messages: List[Dict[str, str]],
	temperature: float = 0.7,
	client: Optional[CausalLLM] = None,
	use_api: bool = False,
) -> str:
	"""Unified chat entry focusing on querying only.

	- If `client` (CausalLLM) is provided, use it (preferred).
	- Else if `use_api` is True, call OpenAI-compatible API using env vars.
	- This function will NOT load models; model loading should be handled outside.
	- Returns content string (may be empty on failure).
	"""
	logger = logging.getLogger(__name__)

	# Prefer provided client
	if client is not None:
		try:
			return client.chat(messages, temperature=temperature)
		except Exception as e:
			logger.warning("Local client chat failed: %s", e)

	# Fallback to API mode if allowed
	if use_api:
		try:
			import os
			import requests
			# Prefer OpenAI-style keys; if missing, reuse Qwen/DashScope envs for compatibility
			api_key = (
				os.getenv("OPENAI_API_KEY")
				or os.getenv("AZURE_OPENAI_API_KEY")
				or os.getenv("CAUSAL_LLM_API_KEY")
				or os.getenv("SILICONFLOW_API_KEY")
				or os.getenv("MODELSCOPE_API_KEY")
				or os.getenv("QWEN_API_KEY")
				or os.getenv("DASHSCOPE_API_KEY")
			)
			# Auto-detect API provider (SiliconFlow vs ModelScope vs DashScope)
			# Priority: Explicit provider key > Generic base URL
			if os.getenv("SILICONFLOW_API_KEY"):
				# SiliconFlow mode (highest priority if key is set)
				api_base = (
					os.getenv("SILICONFLOW_API_BASE")
					or "https://api.siliconflow.cn/v1"
				).rstrip("/")
				api_model = os.getenv("SILICONFLOW_MODEL") or "Qwen/Qwen2.5-7B-Instruct"
			elif os.getenv("MODELSCOPE_API_KEY"):
				# ModelScope mode
				api_base = (
					os.getenv("MODELSCOPE_API_BASE")
					or "https://api-inference.modelscope.cn/v1"
				).rstrip("/")
				api_model = os.getenv("MODELSCOPE_MODEL") or "Qwen/Qwen2.5-7B-Instruct"
			else:
				# DashScope (Aliyun) mode - default
				api_base = (
					os.getenv("CAUSAL_LLM_API_BASE")
					or os.getenv("QWEN_API_BASE")
					or "https://dashscope.aliyuncs.com/compatible-mode/v1"
				).rstrip("/")
				api_model = os.getenv("CAUSAL_LLM_MODEL") or os.getenv("QWEN_MODEL") or "qwen-max-2025-01-25"
			if not api_key:
				logger.warning("API key not configured; cannot call API.")
				return ""
			headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
			payload = {"model": api_model, "messages": messages, "temperature": temperature, "top_p": 1.0}
			resp = requests.post(f"{api_base}/chat/completions", headers=headers, json=payload, timeout=60)
			resp.raise_for_status()
			data = resp.json()
			return data["choices"][0]["message"]["content"]
		except Exception as e:
			logger.warning("API chat failed: %s", e)

	return ""


if __name__ == "__main__":
	import argparse

	logging.basicConfig(level=logging.INFO)

	parser = argparse.ArgumentParser(description="Chat with a transformers model.")
	parser.add_argument(
		"--model",
		type=str,
		default="Qwen/Qwen3-4B-Instruct-2507",
		help="Model name or local path",
	)
	parser.add_argument(
		"--prompt",
		type=str,
		default="Give me a short introduction to large language model.",
		help="User prompt",
	)
	parser.add_argument("--max_new_tokens", type=int, default=512)
	parser.add_argument("--temperature", type=float, default=0.7)
	parser.add_argument("--top_p", type=float, default=1.0)
	args = parser.parse_args()

	# Load via llm_loader and run chat
	model, tokenizer = load_model_and_tokenizer(args.model)
	llm = CausalLLM(model=model, tokenizer=tokenizer)
	out = llm.chat([
		{"role": "user", "content": args.prompt}
	], max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p)
	print(out)

