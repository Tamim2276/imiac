"""Real calls to the local LLM. Run them with: uv run pytest -m real_llm"""

from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from whyfail.adapters.case_files import CaseFiles
from whyfail.adapters.langgraph_agents import LangGraphAgent
from whyfail.adapters.ollama_chat import OllamaChat
from whyfail.adapters.settings import load_agent_settings, load_llm_settings
from whyfail.application.agent_questions import AgentKind
from whyfail.application.agent_run import AgentRun
from whyfail.application.agent_steps import AgentSteps
from whyfail.application.check_llm import make_call_tests, run_call_tests
from whyfail.application.ports import ChatError
from whyfail.domain.cases import Case
from whyfail.domain.labels import Label, LabelKind

ROOT = Path(__file__).parents[2]
SETTINGS = load_llm_settings(ROOT / "configs/llms.yaml").local


@pytest.mark.real_llm
def test_the_local_llm_calls_a_function_and_repeats_itself():
    chat = OllamaChat(SETTINGS)
    tests = make_call_tests(1, seed=1)
    first, second = run_call_tests(chat, tests * 2)
    assert first.passed, first.problem
    assert second.passed, second.problem
    assert first.stats.output_tokens == second.stats.output_tokens


@pytest.mark.real_llm
def test_a_session_that_is_too_long_is_an_error():
    """Ollama must not silently cut off the beginning: there are the rules and the first checks."""
    chat = OllamaChat(SETTINGS)
    chat.start("Reply with one word.", [])
    with pytest.raises(ChatError, match="context"):
        chat.send("six " * SETTINGS.context_tokens)


@pytest.mark.real_llm
def test_after_a_fresh_start_a_whole_run_repeats_exactly():
    """Without a fresh start, Ollama reuses its work from earlier sessions. Then tiny rounding
    differences can change an answer, even with temperature 0 and a fixed seed."""
    case = CaseFiles(ROOT / "data/cases").load("practice_009")
    first, second = _run_after_fresh_start(case), _run_after_fresh_start(case)
    assert first.answer
    assert first == second


def _run_after_fresh_start(case: Case) -> AgentRun:
    """Everything about the run except the time it took."""
    unload = {"model": SETTINGS.model, "keep_alive": 0}
    httpx.post(f"{SETTINGS.host}/api/generate", json=unload, timeout=60).raise_for_status()
    texts = load_agent_settings(ROOT / "configs/agent.yaml")
    steps = AgentSteps(AgentKind.SINGLE, OllamaChat(SETTINGS), texts, ["IPL 2020", "BPL 2020"])
    run = LangGraphAgent(steps).investigate(case, Label(LabelKind.HIDDEN))
    return replace(run, stats=replace(run.stats, seconds=0.0))
