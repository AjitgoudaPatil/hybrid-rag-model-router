"""LLM client abstraction with local Ollama HTTP integration and offline test mock."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

import requests

from .config import OllamaConfig


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    generation_ms: float
    model_name: str


class LLMClient(Protocol):
    def generate(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> LLMResponse:
        ...

    def health_check(self) -> dict[str, Any]:
        ...


class OllamaClient:
    """Synchronous HTTP client for Ollama /api/chat with token and latency accounting."""

    def __init__(self, config: OllamaConfig | None = None) -> None:
        self.config = config or OllamaConfig()
        self.base_url = self.config.base_url.rstrip("/")

    def health_check(self) -> dict[str, Any]:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5.0)
            resp.raise_for_status()
            data = resp.json()
            models = [m.get("name", "") for m in data.get("models", [])]
            return {"ok": True, "base_url": self.base_url, "models": models}
        except Exception as exc:
            return {"ok": False, "base_url": self.base_url, "models": [], "error": str(exc)}

    def generate(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        payload = {
            "model": model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {
                "temperature": self.config.temperature if temperature is None else temperature,
                "num_predict": self.config.max_tokens if max_tokens is None else max_tokens,
            },
        }
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=self.config.timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        text = str(data.get("message", {}).get("content", "")).strip()
        # Ollama returns prompt_eval_count and eval_count; fall back to word*1.3 estimate if omitted.
        prompt_tokens = int(
            data.get("prompt_eval_count") or max(1, int(len((system_prompt + " " + user_prompt).split()) * 1.3))
        )
        completion_tokens = int(
            data.get("eval_count") or max(1, int(len(text.split()) * 1.3))
        )

        return LLMResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            generation_ms=elapsed_ms,
            model_name=model,
        )


class FakeLLMClient:
    """Deterministic zero-network LLM client for unit tests and dry runs."""

    def __init__(self, responses: dict[str, str] | None = None) -> None:
        self.responses = responses or {}
        self.calls: list[dict[str, str]] = []

    def health_check(self) -> dict[str, Any]:
        return {"ok": True, "base_url": "mock://local", "models": ["mock-fast", "mock-strong"]}

    def generate(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> LLMResponse:
        self.calls.append({"model": model, "system_prompt": system_prompt, "user_prompt": user_prompt})

        if "factual consistency evaluator" in system_prompt.lower():
            text = '{"total_claims": 1, "supported_claims": 1, "unsupported_claims": [], "faithfulness_score": 1.0}'
        elif "answer relevance" in system_prompt.lower():
            text = '{"answer_relevance_score": 1.0, "reason": "Directly addresses question."}'
        elif model in self.responses:
            text = self.responses[model]
        else:
            doc_ids = re.findall(r"\[([^\]]+)\]", user_prompt)
            citation = f"[{doc_ids[0]}]" if doc_ids else "[context]"
            text = f"Grounded response from {model} based on {citation}."

        prompt_tokens = max(10, len((system_prompt + " " + user_prompt).split()))
        completion_tokens = max(5, len(text.split()))
        return LLMResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            generation_ms=5.0,
            model_name=model,
        )
