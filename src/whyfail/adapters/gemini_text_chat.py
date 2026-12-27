"""Google's normal text model, Gemini 3.8 Flash.

We use it only for the speech check: does a text model answer like Gemini 3.8 Live, which speaks?
The free tier allows 5 requests per minute and 20 per day. So this chat waits between its requests,
and it is only good for the agent with one prompt.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

from google import genai
from google.genai import types

from whyfail.adapters.settings import GeminiTextSettings
from whyfail.application.ports import (
    ChatError,
    FunctionCall,
    FunctionResult,
    FunctionSpec,
    Reply,
    RunStats,
)

Generate = Callable[..., types.GenerateContentResponse]


class GeminiTextChat:
    """Every request sends the whole session again. We keep it in `_session`."""

    def __init__(
        self,
        settings: GeminiTextSettings,
        api_key: str,
        generate: Generate | None = None,
        wait: Callable[[float], None] = time.sleep,
    ) -> None:
        self.name = settings.model
        self._settings = settings
        self._api_key = api_key
        self._generate = generate or _google_generate(settings, api_key)
        self._wait = wait
        self._config: types.GenerateContentConfig | None = None
        self._session: list[types.Content] = []
        self._stats = RunStats()
        self._last_request: float | None = None

    def start(self, system: str, functions: Sequence[FunctionSpec]) -> None:
        self._session, self._stats = [], RunStats()
        self._config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=[_declare(f) for f in functions])],
            temperature=self._settings.temperature,
            seed=self._settings.seed,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

    def send(self, message: str) -> Reply:
        return self._ask([types.Part(text=message)])

    def send_results(self, results: Sequence[FunctionResult]) -> Reply:
        return self._ask(
            [
                types.Part(
                    function_response=types.FunctionResponse(
                        id=r.call_id or None, name=r.name, response={"result": r.content}
                    )
                )
                for r in results
            ]
        )

    def close(self) -> RunStats:
        stats, self._stats = self._stats, RunStats()
        self._config = None
        return stats

    def _ask(self, parts: list[types.Part]) -> Reply:
        if self._config is None:
            raise ChatError("call start() first")
        self._session.append(types.Content(role="user", parts=parts))
        self._keep_the_limit()
        started = time.perf_counter()
        try:
            response = self._generate(
                model=self.name, contents=list(self._session), config=self._config
            )
        except Exception as error:
            # The message must never contain the key, because errors are saved in the logs.
            text = f"{type(error).__name__}: {error}"
            if self._api_key:
                text = text.replace(self._api_key, "***")
            raise ChatError(f"Gemini error: {text}") from None
        self._count(response, time.perf_counter() - started)
        return self._read(response)

    def _keep_the_limit(self) -> None:
        now = time.monotonic()
        if self._last_request is not None:
            left = self._last_request + self._settings.seconds_between_requests - now
            if left > 0:
                self._wait(left)
        self._last_request = time.monotonic()

    def _count(self, response: types.GenerateContentResponse, seconds: float) -> None:
        usage = response.usage_metadata or types.GenerateContentResponseUsageMetadata()
        self._stats += RunStats(
            replies=1,
            input_tokens=usage.prompt_token_count or 0,
            output_tokens=(usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0),
            seconds=seconds,
        )

    def _read(self, response: types.GenerateContentResponse) -> Reply:
        """The reply goes into the session unchanged, because it can have hidden notes of Gemini."""
        content = response.candidates[0].content if response.candidates else None
        if content is None or not content.parts:
            return Reply()
        self._session.append(content)
        calls = [part.function_call for part in content.parts if part.function_call]
        texts = [part.text for part in content.parts if part.text and not part.thought]
        return Reply(tuple(_as_call(call) for call in calls), "".join(texts).strip())


def _google_generate(settings: GeminiTextSettings, api_key: str) -> Generate:
    options = types.HttpOptions(timeout=int(1000 * settings.timeout_seconds))
    client = genai.Client(api_key=api_key, http_options=options)

    def generate(**request: Any) -> types.GenerateContentResponse:  # noqa: ANN401
        # The function must know the client. Without a user, it closes its connection.
        return client.models.generate_content(**request)

    return generate


def _declare(function: FunctionSpec) -> types.FunctionDeclaration:
    schema = types.JSONSchema.model_validate(function.parameters)
    return types.FunctionDeclaration(
        name=function.name,
        description=function.description,
        parameters=types.Schema.from_json_schema(json_schema=schema),
    )


def _as_call(call: Any) -> FunctionCall:  # noqa: ANN401
    return FunctionCall(id=call.id or "", name=call.name or "", arguments=dict(call.args or {}))
