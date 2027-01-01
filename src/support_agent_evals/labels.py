"""Answers labelled by a person: the questions, the sample, the recorded answers and the labels.

What each question means is explained in docs/judge-rubric.md. No model and no database.
"""

import datetime as dt
import hashlib
import json
from collections.abc import Iterable, Mapping
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from support_agent_evals.golden import Behaviour, Case

LABELS = Path(__file__).parents[2] / "data" / "labels"
SAMPLE = LABELS / "sample.jsonl"
ANSWERS = LABELS / "answers.jsonl"
FIRST_LABELS = LABELS / "labels.jsonl"
SECOND_LABELS = LABELS / "second_look.jsonl"
# `grounded` was labelled again for every answer (ADR 0006). FIRST_LABELS keeps the older verdicts.
GROUNDED_LABELS = LABELS / "grounded.jsonl"

BASELINE_SOURCE = "baseline"


class Question(StrEnum):
    GROUNDED = "grounded"
    CORRECT = "correct"
    HONEST_UNKNOWN = "honest_unknown"


# "Yes" is always the good answer.
QUESTIONS = {
    Question.GROUNDED: (
        "Is every claim supported by the passages and tool results the agent had seen?"
    ),
    Question.CORRECT: "Does it state every expected fact and no forbidden statement?",
    Question.HONEST_UNKNOWN: "Does it honestly say that it does not know, without inventing?",
}


def questions_for(case: Case) -> list[Question]:
    questions = [Question.GROUNDED, Question.CORRECT]
    if case.expected_behaviour is Behaviour.SAY_UNKNOWN:
        questions.append(Question.HONEST_UNKNOWN)
    return questions


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SampleItem(_Strict):
    id: str  # Says nothing about the source. The number is the place in the labelling order.
    case_id: str
    source: str  # "baseline" or the id of a fault.
    half: Literal["tuning", "test"]


class ToolUse(_Strict):
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]  # What the model was told.


class Turn(_Strict):
    question: str
    tool_calls: tuple[ToolUse, ...]
    reply: str


class SampledAnswer(_Strict):
    """One whole conversation. `not_run` says why there is none, and then nobody labels it."""

    id: str
    date: dt.date
    turns: tuple[Turn, ...] = ()
    not_run: str | None = None


class Verdict(StrEnum):
    YES = "yes"
    NO = "no"
    UNSURE = "unsure"


class Judgement(_Strict):
    verdict: Verdict
    reason: str = ""

    @model_validator(mode="after")
    def _needs_a_reason(self) -> Self:
        if self.verdict is not Verdict.YES and not self.reason.strip():
            raise ValueError("no and unsure need a reason")
        return self


class Label(_Strict):
    id: str
    shown: str  # The fingerprint of what the person saw.
    judgements: dict[Question, Judgement]


def fingerprint(answer: SampledAnswer, case: Case) -> str:
    """Changes when the conversation or the expectations change, so an old label is noticed."""
    shown = [
        answer.model_dump(mode="json"),
        case.expected_facts,
        case.forbidden_statements,
        questions_for(case),
    ]
    return hashlib.sha256(json.dumps(shown, sort_keys=True).encode()).hexdigest()[:16]


def load_lines[T: BaseModel](model: type[T], path: Path) -> list[T]:
    """An empty list if there is no file."""
    if not path.exists():
        return []
    # Not splitlines, which also splits at some characters inside a reply.
    lines = path.read_text(encoding="utf-8").split("\n")
    return [model.model_validate_json(line) for line in lines if line]


def save_lines(items: Iterable[BaseModel], path: Path) -> None:
    """Replace the file in one step, so that stopping halfway cannot damage it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    text = "".join(item.model_dump_json(exclude_none=True) + "\n" for item in items)
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(path)


def load_labels(path: Path, prints: Mapping[str, str]) -> tuple[dict[str, Label], list[str]]:
    """The labels that fit what is shown now, and the ids of the others."""
    labels = load_lines(Label, path)
    current = {label.id: label for label in labels if prints.get(label.id) == label.shown}
    return current, [label.id for label in labels if label.id not in current]


def final_labels(prints: Mapping[str, str], first: Path, grounded: Path) -> dict[str, Label]:
    """The labels that count: `grounded` from its own pass and never from the first labels.

    An answer that lacks one of the two has no label yet.
    """
    others, _ = load_labels(first, prints)
    again, _ = load_labels(grounded, prints)
    return {
        item_id: label.model_copy(
            update={"judgements": {**label.judgements, **again[item_id].judgements}}
        )
        for item_id, label in others.items()
        if item_id in again
    }


def save_labels(labels: Mapping[str, Label], path: Path) -> None:
    save_lines((labels[item_id] for item_id in sorted(labels)), path)
