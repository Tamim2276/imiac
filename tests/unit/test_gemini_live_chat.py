"""Test the Gemini adapter with a fake connection that sends the messages Google sends."""

import asyncio
from contextlib import asynccontextmanager

import pytest
from google.genai import types

from whyfail.adapters.gemini_live_chat import GeminiLiveChat
from whyfail.adapters.settings import GeminiSettings
from whyfail.application.ports import ChatError, FunctionResult, FunctionSpec

SETTINGS = GeminiSettings(model="gemini-test", api_version="v1beta", timeout_seconds=0.3)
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
        self._release([(r.id, r.name, r.response) for r in function_responses])

    def _release(self, sent):
        self.sent.append(sent)
        for message in self.script.pop(0):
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


def test_tokens_are_counted():
    usage = types.UsageMetadata(prompt_token_count=120, response_token_count=8)
    chat, _ = open_chat([[types.LiveServerMessage(usage_metadata=usage), speech("Hi"), GENERATED]])
    chat.send("go")
    stats = chat.close()
    assert (stats.input_tokens, stats.output_tokens) == (120, 8)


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
