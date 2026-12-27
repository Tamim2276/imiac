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

# The longest wait for the last token count, when a session is closed.
_COUNT_SECONDS = 15.0
# Every step has its own time limit. This one is for the rest, for example a connection that does
# not close: so many times the limit of a reply.
_LAST_LIMIT = 3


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
            temperature=self._settings.temperature,
            seed=self._settings.seed,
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
        seconds = self._settings.timeout_seconds
        future = asyncio.run_coroutine_threadsafe(work, self._loop)
        try:
            return future.result(_LAST_LIMIT * seconds)
        except TimeoutError as error:
            future.cancel()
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

    A `turn_complete` alone belongs to the reply before this one, so it does not end a reply.
    But it brings the number of tokens, for all replies of its turn together.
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
        self._open_calls: dict[str, FunctionCall] = {}
        self._turn_over = asyncio.Event()
        self._turn_over.set()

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
        for result in results:
            self._open_calls.pop(result.call_id, None)
        return await self._ask(self._live.send_tool_response(function_responses=responses))

    async def close(self) -> None:
        if self._live is None or self._reader is None:
            return
        if not self._waiting and not self._reader.done():
            with contextlib.suppress(Exception):  # only the last token count is lost
                await asyncio.wait_for(self._end_turn(), min(self._timeout, _COUNT_SECONDS))
        self._reader.cancel()
        await self._connection.__aexit__(None, None, None)

    async def _end_turn(self) -> None:
        """Wait for the token count. A silent result ends the turn at once, without a reply."""
        if self._open_calls:
            silent = types.FunctionResponseScheduling.SILENT
            responses = [
                types.FunctionResponse(
                    id=call.id, name=call.name, response={"result": "Done."}, scheduling=silent
                )
                for call in self._open_calls.values()
            ]
            await self._live.send_tool_response(function_responses=responses)
        await self._turn_over.wait()

    async def _ask(self, sending: Awaitable[None]) -> Reply:
        started = time.perf_counter()
        self._spoke, self._generated, self._transcript = False, False, []
        self._waiting = True
        await sending
        reply = await asyncio.wait_for(self._finished.get(), self._timeout)
        self._waiting = False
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
        if usage := message.usage_metadata:
            self.stats += RunStats(
                input_tokens=usage.prompt_token_count or 0,
                output_tokens=(usage.response_token_count or 0) + (usage.thoughts_token_count or 0),
            )
        if message.tool_call and message.tool_call.function_calls:
            self._finish(tuple(_as_call(call) for call in message.tool_call.function_calls))
            return
        if content := message.server_content:
            if self._waiting:
                self._listen(content)
            if content.turn_complete:
                self._turn_over.set()

    def _listen(self, content: types.LiveServerContent) -> None:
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
        self._open_calls |= {call.id: call for call in calls}
        self._turn_over.clear()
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
