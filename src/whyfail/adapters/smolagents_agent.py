"""smolagents, a ready-made agent by Hugging Face, on our cases.

Its `CodeAgent` works in steps: the LLM writes a thought and some Python code, the code runs, and
the LLM reads the output. We use its own instructions and its own loop, and connect two things:

- the LLM: smolagents can ask for the fields `thought` and `code` (its "structured outputs"). We ask
  for them with a function call, because Gemini 3.8 Live speaks, and speech cannot carry code;
- the code: it runs in our closed box.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from importlib.resources import files
from typing import Any

import pandas as pd
import yaml

from whyfail.adapters.python_box import BoxError, CodeStoppedError, PythonBox
from whyfail.application.agent_run import AgentRun, CallRecord, Remark
from whyfail.application.agent_steps import AgentSettings
from whyfail.application.function_specs import parameters
from whyfail.application.outside_agent import (
    OutsideAgent,
    OutsideSettings,
    describe_task,
    read_outside_answer,
)
from whyfail.application.ports import ChatError, ChatModel, FunctionResult, FunctionSpec, Reply
from whyfail.domain.cases import Case
from whyfail.domain.diagnosis import DirectAnswer
from whyfail.domain.labels import Label

# smolagents loads `.env` when it starts, but it does not need our key. And no usage reports.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

from smolagents import ActionStep, CodeAgent, LogLevel, Model  # noqa: E402
from smolagents.local_python_executor import CodeOutput, PythonExecutor  # noqa: E402
from smolagents.models import ChatMessage, MessageRole  # noqa: E402
from smolagents.utils import AgentGenerationError, truncate_content  # noqa: E402

RUN_CODE = "run_code"
_NEXT_STEP = FunctionSpec(
    RUN_CODE,
    "Your next step.",
    parameters(
        thought={"type": "string", "description": "Your thoughts about this step."},
        code={"type": "string", "description": "The Python code of this step."},
    ),
)
_ONE_AT_A_TIME = "Not done. Only one step at a time."
# Our own agents get a reminder like this one, too.
_NO_CALL = f"No function call arrived. Call {RUN_CODE} for your next step."
# The instructions of smolagents ask for a JSON object. This says how to send it.
_HOW_TO_SEND = (
    f"Send every step, also the one with `final_answer`, as a call of the function `{RUN_CODE}`"
    " with the fields `thought` and `code`. Never write or say a step as text."
)


class SmolagentsAgent:
    """`make_box` gives an empty box for every case."""

    name = OutsideAgent.SMOLAGENTS.value

    def __init__(
        self,
        chat: ChatModel,
        texts: AgentSettings,
        settings: OutsideSettings,
        make_box: Callable[[], PythonBox],
    ) -> None:
        self._chat = chat
        self._texts = texts
        self._settings = settings
        self._make_box = make_box

    def investigate(self, case: Case, label: Label) -> AgentRun:
        alert, task = describe_task(case, label, self._chat, self._texts, self._settings)
        run = AgentRun(case.case_id, label, self.name, self._chat.name, alert)
        model, box, saved = _Bridge(self._chat), self._make_box(), _SavedAnswer()
        executor = _BoxExecutor(box, self._settings.most_printed)
        agent = self._make_agent(model, executor, saved)
        error = ""
        try:
            agent.run(task, additional_args={"innings": case.innings, "balls": case.balls})
        except AgentGenerationError as problem:
            if not model.is_full:
                error = str(problem.__cause__ or problem)
        finally:
            box.close()
            stats = self._chat.close()
        error = error or executor.problem
        return replace(
            run,
            calls=_as_calls(agent),
            said=tuple(model.said),
            answer=None if error else saved.answer,
            stats=stats,
            error=error,
        )

    def _make_agent(self, model: _Bridge, executor: _BoxExecutor, saved: _SavedAnswer) -> CodeAgent:
        return CodeAgent(
            tools=[],
            model=model,
            prompt_templates=_read_prompts(),
            instructions=_HOW_TO_SEND,
            executor=executor,
            additional_authorized_imports=list(self._settings.packages),
            max_steps=self._settings.max_steps,
            use_structured_outputs_internally=True,
            final_answer_checks=[saved.check_answer],
            verbosity_level=LogLevel.OFF,
        )


class _SavedAnswer:
    """smolagents asks here if a final answer is fine. If not, the LLM reads why, and goes on."""

    def __init__(self) -> None:
        self.answer: DirectAnswer | None = None

    def check_answer(self, value: object, memory: object, agent: object) -> bool:
        self.answer = read_outside_answer(value)
        return True


class _Bridge(Model):
    """Our LLMs, in the form that smolagents wants.

    smolagents sends the whole conversation every time. Our sessions remember it, so we send only
    the messages after the last reply of the LLM.
    """

    def __init__(self, chat: ChatModel) -> None:
        super().__init__(model_id=chat.name)
        self.said: list[Remark] = []
        self.is_full = False  # the session is longer than the LLM can read
        self._chat = chat
        self._reply: Reply | None = None
        self._steps = 0

    def generate(
        self,
        messages: list[ChatMessage],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, Any] | None = None,
        tools_to_call_from: list[Any] | None = None,
        **_: Any,  # noqa: ANN401
    ) -> ChatMessage:
        if response_format is None:
            # After the last step, smolagents asks for an answer in free text. Our own agents do not
            # get this either: a run without an answer in time is finished, and counts as wrong.
            return ChatMessage(role=MessageRole.ASSISTANT, content="")
        try:
            self._reply = self._ask(messages)
        except ChatError as error:
            self.is_full = "context" in str(error)
            if self.is_full:
                self.said.append(Remark(f"({error})", self._steps))
            raise
        if self._reply.text:
            self.said.append(Remark(self._reply.text, self._steps))
        self._steps += 1
        return ChatMessage(role=MessageRole.ASSISTANT, content=_as_text(self._reply))

    def _ask(self, messages: Sequence[ChatMessage]) -> Reply:
        if self._reply is None:
            system, *others = messages
            self._chat.start(_text_of([system]), [_NEXT_STEP])
            return self._chat.send(_text_of(others))
        own = (MessageRole.ASSISTANT, MessageRole.TOOL_CALL)
        last = max(at for at, message in enumerate(messages) if message.role in own)
        news = _text_of(messages[last + 1 :])
        if not self._reply.calls:
            return self._chat.send(f"{news}\n{_NO_CALL}")
        first, *others = self._reply.calls
        results = [FunctionResult(first.id, first.name, news)]
        results += [FunctionResult(one.id, one.name, _ONE_AT_A_TIME) for one in others]
        return self._chat.send_results(results)


class _BoxExecutor(PythonExecutor):
    """Runs the code of the agent in the closed box. `final_answer` is already in there."""

    def __init__(self, box: PythonBox, most_printed: int) -> None:
        self.problem = ""  # of the box itself. The agent is not to blame
        self._box = box
        self._most_printed = most_printed

    def send_tools(self, tools: dict[str, Any]) -> None:
        """The only tool is `final_answer`."""

    def send_variables(self, variables: dict[str, pd.DataFrame]) -> None:
        self._box.open(variables)

    def __call__(self, code_action: str) -> CodeOutput:
        try:
            reply = self._box.run(code_action)
        except CodeStoppedError as error:
            raise ValueError(str(error)) from None
        except BoxError as error:
            self.problem = self.problem or str(error)
            raise
        logs = truncate_content(reply.logs, self._most_printed)
        if reply.error:
            raise ValueError(f"{logs}\n{reply.error}".strip())
        output = reply.output
        if not reply.final and output is not None:
            output = truncate_content(str(output), self._most_printed)
        return CodeOutput(output=output, logs=logs, is_final_answer=reply.final)


def _as_text(reply: Reply) -> str:
    """smolagents reads the thought and the code from JSON.

    Sometimes an LLM writes or says this JSON as text, often between ``` marks. If it is complete,
    it counts as a step. If a word was heard wrongly, the code fails, and the LLM can try again.
    """
    if not reply.calls:
        marked = re.fullmatch(r"\s*```(?:json)?\s*(\{.*\})\s*```\s*", reply.text, re.DOTALL)
        return marked.group(1) if marked else reply.text
    arguments = reply.calls[0].arguments
    return json.dumps({name: str(arguments.get(name) or "") for name in ("thought", "code")})


def _text_of(messages: Sequence[ChatMessage]) -> str:
    texts = []
    for message in messages:
        parts = message.content or ""
        if isinstance(parts, str):
            parts = [{"text": parts}]
        texts += [part["text"] for part in parts if part.get("text")]
    return "\n\n".join(texts)


def _as_calls(agent: CodeAgent) -> tuple[CallRecord, ...]:
    """Every step of the agent: its code, and what it saw."""
    steps = [one for one in agent.memory.steps if isinstance(one, ActionStep) and one.code_action]
    return tuple(
        CallRecord(
            RUN_CODE,
            {"thought": _thought_of(step), "code": step.code_action},
            "\n".join(part for part in (step.observations, step.error and str(step.error)) if part),
            number,
            OutsideAgent.SMOLAGENTS.value,
        )
        for number, step in enumerate(steps, start=1)
    )


def _thought_of(step: ActionStep) -> str:
    try:
        return str(json.loads(step.model_output)["thought"])
    except (KeyError, TypeError, ValueError):
        return ""


def _read_prompts() -> dict[str, Any]:
    """The original instructions. smolagents itself would read them with the letters of Windows."""
    path = files("smolagents.prompts").joinpath("structured_code_agent.yaml")
    return yaml.safe_load(path.read_text(encoding="utf-8"))
