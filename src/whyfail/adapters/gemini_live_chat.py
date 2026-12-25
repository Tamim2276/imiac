"""Gemini 3.8 Live.

This model answers in speech. A transcript can change codes and numbers, so exact data must
come through function calls. The transcript is returned only as a note.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from contextlib import AbstractAsyncContextManager
from typing import Any, TypeVar

from google import genai
from google.genai import types

from whyfail.adapters.settings import GeminiSettings
from whyfail.application.ports import (
    ChatError,
    FunctionCall,
    FunctionResult,
    FunctionSpec,
    Reply,
    RunStats,
)

T = TypeVar("T")
Connect = Callable[..., AbstractAsyncContextManager[Any]]


class GeminiLiveChat:
    """A normal, blocking chat on top of Google's async Live API."""

    def __init__(
        self, settings: GeminiSettings, api_key: str, connect: Connect | None = None
    ) -> None:
        self.name = settings.model
        self._settings = settings
        self._api_key = api_key
        self._connect = connect or _google_connect(settings, api_key)
        self._session: _Session | None = None
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True).start()

    def start(self, system: str, functions: Sequence[FunctionSpec]) -> None:
        self.close()
        config = types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            output_audio_transcription=types.AudioTranscriptionConfig(),
            system_instruction=system,
            tools=[types.Tool(function_declarations=[_declare(f) for f in functions])],
        )
        connection = self._connect(model=self.name, config=config)
        self._session = _Session(connection, self._settings.timeout_seconds)
        self._run(self._session.open())

    def send(self, message: str) -> Reply:
        return self._run(self._open_session().send(message))

    def send_results(self, results: Sequence[FunctionResult]) -> Reply:
        return self._run(self._open_session().send_results(results))

    def close(self) -> RunStats:
        if self._session is None:
            return RunStats()
        session, self._session = self._session, None
        with contextlib.suppress(ChatError):  # a broken connection is already closed
            self._run(session.close())
        return session.stats

    def _open_session(self) -> _Session:
        if self._session is None:
            raise ChatError("call start() first")
        return self._session

    def _run(self, work: Coroutine[Any, Any, T]) -> T:
        try:
            return asyncio.run_coroutine_threadsafe(work, self._loop).result()
        except TimeoutError as error:
            seconds = self._settings.timeout_seconds
            raise ChatError(f"Gemini sent no reply in {seconds:.0f} seconds") from error
        except Exception as error:
            # The message must never contain the key, because errors are saved in the logs.
            text = f"{type(error).__name__}: {error}"
            if self._api_key:
                text = text.replace(self._api_key, "***")
            raise ChatError(f"Gemini error: {text}") from None


class _Session:
    """One connection. A background task reads everything that Gemini sends.

    A reply is finished when one of these arrives:
    - a function call;
    - `generation_complete` after some speech. `turn_complete` comes many seconds later,
      because Google waits until the speech could have been played;
    - `generation_complete` and then `turn_complete` without any speech. Gemini said nothing.

    A `turn_complete` alone belongs to the reply before this one, so we ignore it.
    """

    def __init__(self, connection: AbstractAsyncContextManager[Any], timeout: float) -> None:
        self.stats = RunStats()
        self._connection = connection
        self._timeout = timeout
        self._live: Any = None
        self._reader: asyncio.Task[None] | None = None
        self._finished: asyncio.Queue[Reply | Exception] = asyncio.Queue()
        self._waiting = False
        self._spoke = False
        self._generated = False
        self._transcript: list[str] = []

    async def open(self) -> None:
        self._live = await asyncio.wait_for(self._connection.__aenter__(), self._timeout)
        self._reader = asyncio.create_task(self._read())

    async def send(self, message: str) -> Reply:
        turn = types.Content(role="user", parts=[types.Part(text=message)])
        return await self._ask(self._live.send_client_content(turns=turn, turn_complete=True))

    async def send_results(self, results: Sequence[FunctionResult]) -> Reply:
        responses = [
            types.FunctionResponse(id=r.call_id, name=r.name, response={"result": r.content})
            for r in results
        ]
        return await self._ask(self._live.send_tool_response(function_responses=responses))

    async def close(self) -> None:
        if self._reader is not None:
            self._reader.cancel()
        if self._live is not None:
            await self._connection.__aexit__(None, None, None)

    async def _ask(self, sending: Awaitable[None]) -> Reply:
        started = time.perf_counter()
        self._spoke, self._generated, self._transcript = False, False, []
        self._waiting = True
        await sending
        reply = await asyncio.wait_for(self._finished.get(), self._timeout)
        self.stats += RunStats(replies=1, seconds=time.perf_counter() - started)
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def _read(self) -> None:
        try:
            while True:
                async for message in self._live.receive():
                    self._handle(message)
        except Exception as error:
            self._finished.put_nowait(error)

    def _handle(self, message: types.LiveServerMessage) -> None:
        if message.usage_metadata:
            self.stats += RunStats(
                input_tokens=message.usage_metadata.prompt_token_count or 0,
                output_tokens=message.usage_metadata.response_token_count or 0,
            )
        if message.tool_call and message.tool_call.function_calls:
            self._finish(tuple(_as_call(call) for call in message.tool_call.function_calls))
            return
        content = message.server_content
        if content is None or not self._waiting:
            return
        if content.model_turn and content.model_turn.parts:
            self._spoke = True
        if content.output_transcription and content.output_transcription.text:
            self._spoke = True
            self._transcript.append(content.output_transcription.text)
        self._generated = self._generated or bool(content.generation_complete)
        if self._generated and (self._spoke or content.turn_complete):
            self._finish(())

    def _finish(self, calls: tuple[FunctionCall, ...]) -> None:
        self._waiting = False
        self._finished.put_nowait(Reply(calls=calls, text="".join(self._transcript).strip()))


def _google_connect(settings: GeminiSettings, api_key: str) -> Connect:
    options = types.HttpOptions(api_version=settings.api_version)
    return genai.Client(api_key=api_key, http_options=options).aio.live.connect


def _declare(function: FunctionSpec) -> types.FunctionDeclaration:
    """BLOCKING makes Gemini wait for the result before it continues."""
    schema = types.JSONSchema.model_validate(function.parameters)
    return types.FunctionDeclaration(
        name=function.name,
        description=function.description,
        parameters=types.Schema.from_json_schema(json_schema=schema),
        behavior=types.Behavior.BLOCKING,
    )


def _as_call(call: types.FunctionCall) -> FunctionCall:
    return FunctionCall(id=call.id or "", name=call.name or "", arguments=dict(call.args or {}))
