"""Faithfulness of Ragas and DeepEval, with our Gemini gateway. Only this imports DeepEval.

Both split the reply into claims and compare them with what the agent saw. It is not a script.
"""

import asyncio
import math
import os
import re
import warnings
from collections.abc import Callable
from typing import Any

from label_answers import Task
from pydantic import BaseModel, ValidationError

from support_agent_evals.gemini import JUDGE_MODEL, RecordedGemini

# Both send usage data unless these are set, and read them early, so this comes before the imports.
# DeepEval would also load a .env file, and with a key of Confident AI it would upload traces.
SWITCHES = {
    "RAGAS_DO_NOT_TRACK": "true",
    "DEEPEVAL_TELEMETRY_OPT_OUT": "1",
    "DEEPEVAL_DISABLE_DOTENV": "1",
    "LANGSMITH_TRACING": "false",
    "LANGCHAIN_TRACING_V2": "false",
}
os.environ.update(SWITCHES)
for _name in ("CONFIDENT_API_KEY", "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"):
    os.environ.pop(_name, None)

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from deepeval.metrics import FaithfulnessMetric
    from deepeval.models import DeepEvalBaseLLM
    from deepeval.test_case import LLMTestCase
    from ragas.llms.base import InstructorBaseRagasLLM
    from ragas.metrics.collections import Faithfulness


class UnusableReply(Exception):
    """Gemini's reply does not fit what the metric asked for, so there is no score."""


def _ask[T: BaseModel](gemini: RecordedGemini, prompt: str, model: type[T], call: str) -> T:
    reply = gemini.ask(prompt, _schema(model), call=call)
    try:
        return model.model_validate(reply.data)
    except ValidationError as error:
        raise UnusableReply(call) from error


def _schema(model: type[BaseModel]) -> dict[str, Any]:
    """Gemini does not list `default` among the fields it supports."""

    def clean(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items() if k != "default"}
        return [clean(v) for v in value] if isinstance(value, list) else value

    cleaned: dict[str, Any] = clean(model.model_json_schema())
    return cleaned


class RagasGemini(InstructorBaseRagasLLM):
    def __init__(self, gemini: RecordedGemini, name: str) -> None:
        self._gemini = gemini
        self._name = name

    def generate(self, prompt: str, response_model: type[Any]) -> Any:
        call = f"{self._name} ragas {response_model.__name__}"
        return _ask(self._gemini, prompt, response_model, call)

    async def agenerate(self, prompt: str, response_model: type[Any]) -> Any:
        return self.generate(prompt, response_model)


class DeepEvalGemini(DeepEvalBaseLLM):  # type: ignore[no-untyped-call]
    def __init__(self, gemini: RecordedGemini, name: str) -> None:
        self._gemini = gemini
        self._name = name
        super().__init__(JUDGE_MODEL)

    def load_model(self, *args: Any, **kwargs: Any) -> Any:
        return self

    def generate(self, prompt: str, schema: type[BaseModel]) -> Any:
        return _ask(self._gemini, prompt, schema, f"{self._name} deepeval {schema.__name__}")

    async def a_generate(self, prompt: str, schema: type[BaseModel]) -> Any:
        return self.generate(prompt, schema)

    def get_model_name(self, *args: Any, **kwargs: Any) -> str:
        return JUDGE_MODEL


def seen(task: Task) -> list[str]:
    """What counts as seen in the rubric: the date, the customer's words and all tool results."""
    parts = [f"Today is {task.answer.date}."]
    for turn in task.answer.turns:
        parts.append(f"The customer wrote: {turn.question}")
        for call in turn.tool_calls:
            if "passages" in call.result:
                for passage in call.result["passages"]:
                    heading = f"{passage['heading']}: " if passage["heading"] else ""
                    parts.append(heading + passage["text"])
            else:
                parts.append(f"Result of {call.name}({call.arguments}): {call.result}")
    return list(dict.fromkeys(parts))


def replies(task: Task) -> str:
    """All replies, without citations. Those are left to the code checks."""
    ids = {
        passage["document_id"]
        for turn in task.answer.turns
        for call in turn.tool_calls
        for passage in call.result.get("passages", [])
    }

    def drop(match: re.Match[str]) -> str:
        return "" if {part.strip() for part in match[1].split(",")} <= ids else match[0]

    text = "\n".join(turn.reply for turn in task.answer.turns)
    return re.sub(r" ?\[([^\[\]]+)\]", drop, text)


def questions(task: Task) -> str:
    return "\n".join(turn.question for turn in task.answer.turns)


def ragas_score(task: Task, gemini: RecordedGemini) -> float:
    metric = Faithfulness(llm=RagasGemini(gemini, task.id))
    result = asyncio.run(
        metric.ascore(
            user_input=questions(task), response=replies(task), retrieved_contexts=seen(task)
        )
    )
    # Ragas gives NaN for a reply without claims. The rubric calls that grounded.
    return 1.0 if math.isnan(result.value) else float(result.value)


def deepeval_score(task: Task, gemini: RecordedGemini) -> float:
    """With `penalize_ambiguous_claims`, a claim that the context does not mention counts as wrong.

    That is what the rubric says. By default, DeepEval counts only contradictions.
    """
    metric = FaithfulnessMetric(
        model=DeepEvalGemini(gemini, task.id),
        include_reason=False,  # It costs another request and does not change the score.
        async_mode=False,
        penalize_ambiguous_claims=True,
    )
    case = LLMTestCase(
        input=questions(task), actual_output=replies(task), retrieval_context=seen(task)
    )
    return float(metric.measure(case, _show_indicator=False))


SCORERS: dict[str, Callable[[Task, RecordedGemini], float]] = {
    "ragas": ragas_score,
    "deepeval": deepeval_score,
}
# The most requests that one answer needs.
REQUESTS = {"ragas": 2, "deepeval": 3}
