"""Test the adapter for Google's text model with a fake `generate_content`."""

from types import SimpleNamespace

import pytest
from google.genai import types

from whyfail.adapters import gemini_text_chat
from whyfail.adapters.gemini_text_chat import GeminiTextChat
from whyfail.adapters.settings import GeminiTextSettings
from whyfail.application.ports import ChatError, FunctionResult, FunctionSpec

SETTINGS = GeminiTextSettings(
    model="gemini-text-test", temperature=0, seed=7, timeout_seconds=1, seconds_between_requests=13
)
CHECK = FunctionSpec(
    "check",
    "Run a check.",
    {
        "type": "object",
        "properties": {"period": {"type": "string", "enum": ["A", "B"]}},
        "required": ["period"],
    },
)


def response(*parts, tokens=(100, 10, 5)):
    found, written, thought = tokens
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=list(parts)))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=found, candidates_token_count=written, thoughts_token_count=thought
        ),
    )


def tool_call(name, **arguments):
    return types.Part(
        function_call=types.FunctionCall(id="c1", name=name, args=arguments),
        thought_signature=b"secret note",
    )


class FakeGoogle:
    def __init__(self, *responses):
        self._responses = list(responses)
        self.requests = []

    def __call__(self, **request):
        self.requests.append(request)
        reply = self._responses.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def connect(*responses, key="my-key"):
    google, waited = FakeGoogle(*responses), []
    return GeminiTextChat(SETTINGS, key, google, waited.append), google, waited


def test_a_session_with_a_function_call():
    done = types.Part(text="Done.")
    chat, google, _ = connect(response(tool_call("check", period="B")), response(done))
    chat.start("Find the cause.", [CHECK])
    reply = chat.send("ALERT")
    (call,) = reply.calls
    assert (call.id, call.name, call.arguments) == ("c1", "check", {"period": "B"})
    assert chat.send_results([FunctionResult("c1", "check", "A | 8")]).text == "Done."

    first, second = google.requests
    assert first["model"] == "gemini-text-test"
    config = first["config"]
    assert (config.system_instruction, config.temperature, config.seed) == ("Find the cause.", 0, 7)
    (declared,) = config.tools[0].function_declarations
    assert (declared.name, declared.parameters.required) == ("check", ["period"])
    assert declared.parameters.properties["period"].enum == ["A", "B"]
    # Every request has the whole session, with the reply as Google sent it.
    assert [one.role for one in second["contents"]] == ["user", "model", "user"]
    assert second["contents"][1].parts[0].thought_signature == b"secret note"
    answer = second["contents"][2].parts[0].function_response
    assert (answer.id, answer.name, answer.response) == ("c1", "check", {"result": "A | 8"})


def test_it_counts_the_tokens_and_starts_again():
    text = types.Part(text="Hello")
    chat, google, _ = connect(response(text), response(text), response(text))
    chat.start("", [])
    chat.send("one")
    chat.send("two")
    stats = chat.close()
    assert (stats.replies, stats.input_tokens, stats.output_tokens) == (2, 200, 30)
    chat.start("", [])
    chat.send("three")
    assert chat.close().replies == 1
    assert len(google.requests[2]["contents"]) == 1  # the old session is gone


def test_it_waits_between_two_requests():
    text = types.Part(text="Hello")
    chat, _, waited = connect(response(text), response(text))
    for message in ("one", "two"):
        chat.start("", [])
        chat.send(message)
    assert len(waited) == 1
    assert 12 < waited[0] <= 13


def test_thoughts_are_no_answer():
    chat, _, _ = connect(response(types.Part(text="Hm.", thought=True), types.Part(text="Yes.")))
    chat.start("", [])
    assert chat.send("?").text == "Yes."


def test_an_empty_response_is_an_empty_reply():
    chat, _, _ = connect(types.GenerateContentResponse())
    chat.start("", [])
    reply = chat.send("?")
    assert (reply.calls, reply.text) == ((), "")


def test_an_error_never_shows_the_key():
    chat, _, _ = connect(RuntimeError("429 for key=my-key: too many requests"))
    chat.start("", [])
    with pytest.raises(ChatError) as error:
        chat.send("?")
    assert "too many requests" in str(error.value)
    assert "my-key" not in str(error.value)


def test_a_session_must_be_open():
    chat, _, _ = connect()
    with pytest.raises(ChatError, match="start"):
        chat.send("?")


def test_the_connection_to_google_stays_open(monkeypatch):
    """Google's client closes itself when nobody uses it any more."""

    class Client:
        is_open = True

        def __init__(self, **options):
            assert options["http_options"].timeout == 1000  # milliseconds
            self.models = SimpleNamespace(generate_content=self.answer)

        def __del__(self):
            Client.is_open = False

        @staticmethod
        def answer(**_):
            assert Client.is_open
            return response(types.Part(text="Hello"))

    monkeypatch.setattr(gemini_text_chat.genai, "Client", Client)
    chat = GeminiTextChat(SETTINGS, "my-key")
    chat.start("", [])
    assert chat.send("?").text == "Hello"
