import json

import httpx
import pytest

from whyfail.adapters.ollama_chat import OllamaChat
from whyfail.adapters.settings import LocalSettings
from whyfail.application.ports import (
    ChatError,
    FunctionCall,
    FunctionResult,
    FunctionSpec,
    Reply,
)

SETTINGS = LocalSettings(
    model="test:1b",
    host="http://ollama",
    temperature=0,
    seed=7,
    context_tokens=16384,
    max_output_tokens=100,
    thinking=False,
    timeout_seconds=5,
)
CHECK = FunctionSpec("check", "Run a check.", {"type": "object", "properties": {}})


def make_chat(answers, requests):
    """An OllamaChat that talks to a fake server. `requests` collects what it sends."""

    def server(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        requests.append((request.url.path, body))
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, httpx.Response) else httpx.Response(200, json=answer)

    client = httpx.Client(base_url=SETTINGS.host, transport=httpx.MockTransport(server))
    return OllamaChat(SETTINGS, client)


def tool_answer(name, arguments):
    message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
    }
    return {"message": message, "prompt_eval_count": 50, "eval_count": 9}


def test_a_function_call_and_its_result():
    requests = []
    text = {"message": {"role": "assistant", "content": "ok"}, "eval_count": 1}
    chat = make_chat([tool_answer("check", {"code": "Venue_07"}), text], requests)
    chat.start("system text", [CHECK])

    first = chat.send("go")
    (call,) = first.calls
    assert (call.name, call.arguments) == ("check", {"code": "Venue_07"})

    second = chat.send_results([FunctionResult(call.id, "check", "42")])
    assert (second.calls, second.text) == ((), "ok")

    _, body = requests[1]
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "tool"]
    assert body["messages"][3] == {"role": "tool", "tool_name": "check", "content": "42"}
    assert body["options"] == {"temperature": 0, "seed": 7, "num_ctx": 16384, "num_predict": 100}
    assert (body["think"], body["stream"]) == (False, False)
    assert (body["truncate"], body["shift"]) == (False, False)  # a too long session is an error
    assert body["tools"][0]["function"]["name"] == "check"

    stats = chat.close()
    assert (stats.replies, stats.input_tokens, stats.output_tokens) == (2, 50, 10)


def test_a_new_session_forgets_the_old_one():
    requests = []
    chat = make_chat([tool_answer("check", {}), tool_answer("check", {})], requests)
    for message in ("first case", "second case"):
        chat.start("s", [CHECK])
        chat.send(message)
        assert chat.close().replies == 1
    assert "first case" not in json.dumps(requests[1])


def test_several_calls_get_different_ids():
    message = {"tool_calls": [{"function": {"name": "check", "arguments": {}}}] * 2}
    chat = make_chat([{"message": message}], [])
    chat.start("s", [CHECK])
    calls = chat.send("go").calls
    assert all(isinstance(call, FunctionCall) for call in calls)
    assert len({call.id for call in calls}) == 2


@pytest.mark.parametrize(
    "answer", [httpx.ConnectError("refused"), httpx.Response(404, text="model not found")]
)
def test_problems_become_chat_errors(answer):
    chat = make_chat([answer], [])
    chat.start("s", [CHECK])
    with pytest.raises(ChatError):
        chat.send("go")
    assert chat.close().replies == 0


def test_load_explains_a_wrong_model_name():
    models = [{"name": "test:latest", "size": 1, "size_vram": 1}]
    chat = make_chat([{"done": True}, {"models": models}], [])
    with pytest.raises(ChatError, match="test:latest"):
        chat.load()


def test_load_reports_the_share_on_the_gpu():
    requests = []
    models = [{"name": "other", "size": 1, "size_vram": 1}]
    models.append({"name": "test:1b", "size": 1000, "size_vram": 750})
    chat = make_chat([{"done": True}, {"models": models}], requests)
    assert chat.load() == 0.75
    assert requests[0][1]["options"]["num_ctx"] == 16384


def test_a_reply_that_is_too_long_leaves_a_note():
    """Ollama drops half a function call, so the reply looks empty."""
    message = {"role": "assistant", "content": ""}
    chat = make_chat([{"message": message, "eval_count": 100, "done_reason": "length"}], [])
    chat.start("system text", [CHECK])
    assert chat.send("go") == Reply(text="(cut off after 100 tokens)")


def test_a_function_call_that_ollama_cannot_read_gets_a_second_try():
    """At temperature 0, a new run would end in the same way. So the session goes on."""
    requests = []
    broken = httpx.Response(500, json={"error": "XML syntax error on line 37: unexpected EOF"})
    chat = make_chat([broken, tool_answer("check", {})], requests)
    chat.start("system text", [CHECK])
    first = chat.send("go")
    assert first.calls == ()
    assert "XML syntax error" in first.text  # for the log
    second = chat.send("Call a function now.")
    assert second.calls[0].name == "check"
    said = [message["content"] for message in requests[-1][1]["messages"]]
    assert said == ["system text", "go", "", "Call a function now."]
    assert chat.close().replies == 2


def test_which_program_and_which_model_answer():
    models = {"models": [{"name": "other:1b", "digest": "1"}, {"name": "test:1b", "digest": "2"}]}
    shown = {"parameters": "temperature    1\ntop_k          20"}
    requests = []
    chat = make_chat([models, shown, {"version": "0.40.26"}], requests)
    expected = {"ollama": "0.40.26", "digest": "2", "parameters": "temperature 1 top_k 20"}
    assert chat.describe() == expected
    assert requests[1] == ("/api/show", {"model": "test:1b", "stream": False})


def test_a_model_that_ollama_does_not_have_cannot_be_described():
    with pytest.raises(ChatError, match="does not have test:1b"):
        make_chat([{"models": []}], []).describe()
