"""Test the Gemini adapter with a fake connection that sends the messages Google sends."""

import asyncio
import time
from contextlib import asynccontextmanager

import pytest
from google.genai import types

from whyfail.adapters.gemini_live_chat import GeminiLiveChat
from whyfail.adapters.settings import GeminiSettings
from whyfail.application.ports import ChatError, FunctionResult, FunctionSpec

SETTINGS = GeminiSettings(
    model="gemini-test", api_version="v1beta", temperature=0, seed=7, timeout_seconds=0.3
)
CHECK = FunctionSpec(
    "check",
    "Run a check.",
    {
        "type": "object",
        "properties": {
            "code": {"type": "string"},
            "period": {"type": "string", "enum": ["A", "B"]},
        },
        "required": ["code"],
    },
)


def server(**content):
    return types.LiveServerMessage(server_content=types.LiveServerContent(**content))


def speech(text):
    return server(output_transcription=types.Transcription(text=text))


def tool_call(*calls):
    functions = [types.FunctionCall(id=i, name=n, args=a) for i, n, a in calls]
    return types.LiveServerMessage(tool_call=types.LiveServerToolCall(function_calls=functions))


GENERATED = server(generation_complete=True)
TURN_DONE = server(turn_complete=True)


class FakeConnection:
    """After every message that we send, the server releases the next part of the script."""

    def __init__(self, script):
        self.script = [list(part) for part in script]
        self.sent = []
        self.opened = self.closed = 0
        self.config = None

    @asynccontextmanager
    async def connect(self, model, config):
        self.config, self.opened = config, self.opened + 1
        self.messages = asyncio.Queue()
        try:
            yield self
        finally:
            self.closed += 1

    async def send_client_content(self, turns, turn_complete):
        self._release(turns.parts[0].text)

    async def send_tool_response(self, function_responses):
        self.silent = [
            r.scheduling is types.FunctionResponseScheduling.SILENT for r in function_responses
        ]
        self._release([(r.id, r.name, r.response) for r in function_responses])

    def _release(self, sent):
        """The messages come a moment later, as from a real server."""
        self.sent.append(sent)
        asyncio.get_running_loop().call_later(0.02, self._deliver, self.script.pop(0))

    def _deliver(self, messages):
        for message in messages:
            self.messages.put_nowait(message)

    async def receive(self):
        while True:
            message = await self.messages.get()
            if isinstance(message, Exception):
                raise message
            yield message
            if message.server_content and message.server_content.turn_complete:
                return


def open_chat(script, api_key="secret-key"):
    connection = FakeConnection(script)
    chat = GeminiLiveChat(SETTINGS, api_key, connection.connect)
    chat.start("system text", [CHECK])
    return chat, connection


def test_function_calls_arrive_as_exact_data():
    chat, connection = open_chat(
        [
            [tool_call(("id-1", "check", {"code": "Venue_07"}))],
            [speech("All "), speech("done."), GENERATED],
        ]
    )
    first = chat.send("go")
    assert (first.calls[0].id, first.calls[0].name) == ("id-1", "check")
    assert first.calls[0].arguments == {"code": "Venue_07"}

    second = chat.send_results([FunctionResult("id-1", "check", "42")])
    assert (second.calls, second.text) == ((), "All done.")
    assert connection.sent == ["go", [("id-1", "check", {"result": "42"})]]

    assert chat.close().replies == 2
    assert (connection.opened, connection.closed) == (1, 1)


def test_gemini_must_wait_for_results_and_answers_in_audio():
    chat, connection = open_chat([])
    (tool,) = connection.config.tools
    (function,) = tool.function_declarations
    assert function.behavior is types.Behavior.BLOCKING
    assert function.parameters.required == ["code"]
    assert function.parameters.properties["period"].enum == ["A", "B"]
    assert connection.config.response_modalities == [types.Modality.AUDIO]
    assert (connection.config.temperature, connection.config.seed) == (0, 7)
    chat.close()


def test_late_messages_do_not_end_the_next_reply():
    late = [speech(" Bye."), server(interrupted=True), TURN_DONE]
    chat, _ = open_chat(
        [
            [speech("Hello."), GENERATED],
            [*late, tool_call(("id-2", "check", {"code": "Team_01"}))],
        ]
    )
    assert chat.send("hi").text == "Hello."
    reply = chat.send("Please call a function.")
    assert reply.calls[0].arguments == {"code": "Team_01"}
    chat.close()


def test_a_second_call_that_arrives_early_is_not_lost():
    chat, _ = open_chat(
        [
            [tool_call(("a", "check", {"code": "1"})), tool_call(("b", "check", {"code": "2"}))],
            [],
        ]
    )
    assert chat.send("go").calls[0].id == "a"
    assert chat.send_results([FunctionResult("a", "check", "ok")]).calls[0].id == "b"
    chat.close()


def end_of_turn(prompt, response, thoughts):
    """Gemini counts the tokens of a whole turn in the last message of the turn."""
    usage = types.UsageMetadata(
        prompt_token_count=prompt, response_token_count=response, thoughts_token_count=thoughts
    )
    content = types.LiveServerContent(turn_complete=True)
    return types.LiveServerMessage(usage_metadata=usage, server_content=content)


def test_the_tokens_of_every_turn_are_added_up():
    chat, _ = open_chat(
        [
            [speech("Hi"), GENERATED, end_of_turn(120, 8, None)],
            [speech("Bye"), GENERATED, end_of_turn(200, 5, 40)],
        ]
    )
    chat.send("go")
    chat.send("go on")
    stats = chat.close()
    assert (stats.replies, stats.input_tokens, stats.output_tokens) == (2, 320, 53)


def test_a_silent_result_brings_the_tokens_when_the_last_reply_was_a_function_call():
    chat, connection = open_chat(
        [
            [tool_call(("id-1", "check", {"code": "1"}))],
            [tool_call(("id-2", "check", {"code": "2"}))],
            [end_of_turn(500, 30, 10)],
        ]
    )
    chat.send("go")
    chat.send_results([FunctionResult("id-1", "check", "ok")])
    assert connection.silent == [False]

    stats = chat.close()
    assert connection.sent[-1] == [("id-2", "check", {"result": "Done."})]
    assert connection.silent == [True]
    assert (stats.replies, stats.input_tokens, stats.output_tokens) == (2, 500, 40)
    assert connection.closed == 1


def test_a_connection_that_does_not_open_or_close_cannot_block_the_program():
    class Stuck(FakeConnection):
        @asynccontextmanager
        async def connect(self, model, config):
            self.messages = asyncio.Queue()
            try:
                yield self
            finally:
                await asyncio.sleep(60)

    connection = Stuck([[speech("Hi"), GENERATED, TURN_DONE]])
    chat = GeminiLiveChat(SETTINGS, "key", connection.connect)
    chat.start("system text", [CHECK])
    assert chat.send("go").text == "Hi"
    started = time.monotonic()
    assert chat.close().replies == 1
    assert time.monotonic() - started < 5


def test_a_missing_token_count_does_not_stop_the_run():
    chat, connection = open_chat([[tool_call(("id-1", "check", {"code": "1"}))], []])
    chat.send("go")
    assert chat.close().input_tokens == 0
    assert connection.closed == 1


def test_a_silent_end_is_an_empty_reply_and_not_a_long_wait():
    chat, _ = open_chat([[GENERATED, TURN_DONE]])
    reply = chat.send("go")
    assert (reply.calls, reply.text) == ((), "")
    chat.close()


def test_no_message_at_all_is_an_error_after_the_time_limit():
    chat, connection = open_chat([[]])
    with pytest.raises(ChatError, match="no reply"):
        chat.send("go")
    chat.close()
    assert connection.closed == 1


def test_errors_never_show_the_key():
    chat, _ = open_chat([[RuntimeError("bad request, key=secret-key")]])
    with pytest.raises(ChatError) as caught:
        chat.send("go")
    assert "secret-key" not in str(caught.value)
    assert "***" in str(caught.value)
    chat.close()


def test_every_start_opens_a_new_session():
    chat, connection = open_chat([])
    chat.start("system text", [CHECK])
    chat.close()
    assert (connection.opened, connection.closed) == (2, 2)
    assert chat.close().replies == 0
    with pytest.raises(ChatError):
        chat.send("go")
