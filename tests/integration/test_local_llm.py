"""One real call to the local LLM. Run it with: uv run pytest -m real_llm"""

from pathlib import Path

import pytest

from whyfail.adapters.ollama_chat import OllamaChat
from whyfail.adapters.settings import load_llm_settings
from whyfail.application.check_llm import make_call_tests, run_call_tests

CONFIG = Path(__file__).parents[2] / "configs/llms.yaml"


@pytest.mark.real_llm
def test_the_local_llm_calls_a_function_and_repeats_itself():
    chat = OllamaChat(load_llm_settings(CONFIG).local)
    tests = make_call_tests(1, seed=1)
    first, second = run_call_tests(chat, tests * 2)
    assert first.passed, first.problem
    assert second.passed, second.problem
    assert first.stats.output_tokens == second.stats.output_tokens
