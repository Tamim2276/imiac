"""A local LLM that runs in Ollama, on this PC or on Kaggle."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import httpx

from whyfail.adapters.settings import LocalSettings
from whyfail.application.ports import (
    ChatError,
    FunctionCall,
    FunctionResult,
    FunctionSpec,
    Reply,
    RunStats,
)


class OllamaChat:
    """Ollama has no memory of its own, so we send the whole session every time."""

    def __init__(self, settings: LocalSettings, client: httpx.Client | None = None) -> None:
        self.name = settings.model
        self._settings = settings
        self._client = client or httpx.Client(
            base_url=settings.host, timeout=settings.timeout_seconds
        )
        self._messages: list[dict[str, Any]] = []
        self._tools: list[dict[str, Any]] = []
        self._stats = RunStats()

    def start(self, system: str, functions: Sequence[FunctionSpec]) -> None:
        self._messages = [{"role": "system", "content": system}]
        self._tools = [_as_tool(function) for function in functions]
        self._stats = RunStats()

    def send(self, message: str) -> Reply:
        self._messages.append({"role": "user", "content": message})
        return self._ask()

    def send_results(self, results: Sequence[FunctionResult]) -> Reply:
        self._messages += [
            {"role": "tool", "tool_name": result.name, "content": result.content}
            for result in results
        ]
        return self._ask()

    def close(self) -> RunStats:
        stats, self._stats = self._stats, RunStats()
        self._messages = []
        return stats

    def load(self) -> float:
        """Load the model, and return the share of it that is on the GPU (0 to 1)."""
        self._post("/api/generate", {"model": self.name, "options": self._options()})
        loaded = {model["name"]: model for model in self._get("/api/ps")["models"]}
        if self.name not in loaded:
            raise ChatError(f"use the full model name, one of: {', '.join(loaded)}")
        return loaded[self.name]["size_vram"] / loaded[self.name]["size"]

    def _ask(self) -> Reply:
        started = time.perf_counter()
        data = self._post(
            "/api/chat",
            {
                "model": self.name,
                "messages": self._messages,
                "tools": self._tools,
                "think": self._settings.thinking,
                # Without these two, Ollama silently cuts off the beginning of a long session.
                "truncate": False,
                "shift": False,
                "options": self._options(),
            },
        )
        self._stats += RunStats(
            replies=1,
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            seconds=time.perf_counter() - started,
        )
        self._messages.append(data["message"])
        return self._as_reply(data["message"])

    def _as_reply(self, message: dict[str, Any]) -> Reply:
        calls = tuple(
            FunctionCall(
                id=call.get("id") or f"call_{len(self._messages)}_{number}",
                name=call["function"]["name"],
                arguments=call["function"].get("arguments") or {},
            )
            for number, call in enumerate(message.get("tool_calls") or [])
        )
        return Reply(calls=calls, text=message.get("content") or "")

    def _options(self) -> dict[str, Any]:
        return {
            "temperature": self._settings.temperature,
            "seed": self._settings.seed,
            "num_ctx": self._settings.context_tokens,
            "num_predict": self._settings.max_output_tokens,
        }

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", path, json={**body, "stream": False})

    def _get(self, path: str) -> dict[str, Any]:
        return self._request("GET", path)

    def _request(self, method: str, path: str, **options: Any) -> dict[str, Any]:  # noqa: ANN401
        try:
            response = self._client.request(method, path, **options)
        except httpx.HTTPError as error:
            raise ChatError(f"Ollama did not answer: {error!r}") from error
        if response.is_error:
            raise ChatError(f"Ollama error {response.status_code}: {response.text[:300]}")
        return response.json()


def _as_tool(function: FunctionSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": function.name,
            "description": function.description,
            "parameters": function.parameters,
        },
    }
