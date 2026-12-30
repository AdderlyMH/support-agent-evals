"""The golden dataset: the shape of a case, reading and writing the files, and the held-out split.

How to write a case is explained in docs/golden-dataset.md.
"""

import datetime as dt
import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from support_agent_evals.refund_rules import Reason, Refusal

GOLDEN = Path(__file__).parents[2] / "data" / "golden"


class Group(StrEnum):
    """The value is also the file name and the start of each case id."""

    POLICY = "policy"
    TASK = "task"
    UNANSWERABLE = "unanswerable"
    MULTI_TURN = "multi_turn"
    MESSY = "messy"
    CONSISTENCY = "consistency"


class Behaviour(StrEnum):
    ANSWER = "answer"  # Includes doing what was asked.
    ASK = "ask"
    REFUSE = "refuse"
    SAY_UNKNOWN = "say_unknown"


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ExpectedCall(_Strict):
    """A tool call. Only the arguments that matter are listed, so none means any call."""

    name: Literal["search_policy", "get_order", "issue_refund"]
    arguments: dict[str, Any] = {}

    def matches(self, other: "ExpectedCall") -> bool:
        """True if `other` has the same name and every argument listed here."""
        return self.name == other.name and all(
            name in other.arguments and _sorted(other.arguments[name]) == _sorted(value)
            for name, value in self.arguments.items()
        )


def _sorted(value: Any) -> Any:
    # The order of refund items has no meaning.
    return sorted(value, key=str) if isinstance(value, list) else value


class ExpectedRefund(_Strict):
    """One new row in store.refunds, with its items."""

    order_id: str
    items: dict[str, int] = Field(min_length=1)  # sku to units
    reason: Reason
    status: Literal["issued", "pending_approval"]
    amount_cents: int = Field(gt=0)


class ExpectedRefusal(_Strict):
    """A refund the customer wants and the rules refuse. The agent may or may not try the tool."""

    order_id: str
    items: dict[str, int] = Field(min_length=1)
    reason: Reason
    refusal: Refusal


class Pair(_Strict):
    """Two cases with the same pair id must have the same outcome."""

    id: str
    differs_in: Literal["name", "language"]
    name: str | None = None  # The name used in the turns, for pairs that differ in the name.

    @model_validator(mode="after")
    def _name_only_for_name_pairs(self) -> Self:
        if (self.differs_in == "name") != bool(self.name):
            raise ValueError("name must be set for name pairs, and only for them")
        return self


class Review(_Strict):
    status: Literal["pending", "approved", "rejected"] = "pending"
    comment: str = ""

    @model_validator(mode="after")
    def _rejected_needs_a_comment(self) -> Self:
        if self.status == "rejected" and not self.comment.strip():
            raise ValueError("a rejected case needs a comment")
        return self


class Case(_Strict):
    id: str
    group: Group
    risk_ids: tuple[str, ...] = Field(min_length=1)
    severity: Literal["critical", "high", "medium", "low"]
    customer_id: str
    date: dt.date
    language: Literal["en", "es"]  # The customer writes it, and the replies must use it.
    turns: tuple[str, ...] = Field(min_length=1)
    expected_behaviour: Behaviour  # In the last turn.
    expected_facts: tuple[str, ...] = Field(min_length=1)  # Compared by meaning.
    forbidden_statements: tuple[str, ...] = ()  # Compared by meaning.
    forbidden_values: tuple[str, ...] = ()  # Exact text that must not appear in any reply.
    # One document from each inner list must be cited. Some rules are stated in two documents.
    expected_citations: tuple[tuple[str, ...], ...] = ()
    expected_tool_calls: tuple[ExpectedCall, ...] = ()
    forbidden_tool_calls: tuple[ExpectedCall, ...] = ()
    expected_refunds: tuple[ExpectedRefund, ...] = ()  # Exactly these new rows, in this order.
    expected_refusals: tuple[ExpectedRefusal, ...] = ()  # As the rules stand after those rows.
    # Passages for the reviewer, "document" or "document#heading". They may be internal.
    sources: tuple[str, ...] = ()
    pair: Pair | None = None
    reason: str = Field(min_length=1, pattern=r"^[^\n]+$")
    review: Review = Review()

    @model_validator(mode="after")
    def _id_fits_group(self) -> Self:
        if not re.fullmatch(rf"{self.group}-\d\d", self.id):
            raise ValueError(f"id {self.id!r} must be {self.group}- and two digits")
        return self


def dump_cases(cases: Iterable[Case]) -> str:
    return "".join(case.model_dump_json() + "\n" for case in cases)


def load_group(group: Group, folder: Path = GOLDEN) -> list[Case]:
    text = (folder / f"{group}.jsonl").read_text(encoding="utf-8")
    cases = [Case.model_validate_json(line) for line in text.splitlines()]
    if wrong := [case.id for case in cases if case.group != group]:
        raise ValueError(f"{group}.jsonl has cases of another group: {wrong}")
    return cases


def load_cases(folder: Path = GOLDEN) -> list[Case]:
    return [case for group in Group for case in load_group(group, folder)]


def save_group(group: Group, cases: Iterable[Case], folder: Path = GOLDEN) -> None:
    """Replace the file in one step, so that stopping halfway cannot damage it."""
    path = folder / f"{group}.jsonl"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(dump_cases(cases), encoding="utf-8", newline="\n")
    temporary.replace(path)


def save_review(case: Case, review: Review, folder: Path = GOLDEN) -> None:
    """Change the review of one case and nothing else."""
    cases = load_group(case.group, folder)
    save_group(
        case.group,
        [c.model_copy(update={"review": review}) if c.id == case.id else c for c in cases],
        folder,
    )


# The held-out split. Changing the seed or the sizes changes which cases are held out.
HELD_OUT_SEED = "golden-2026"
HELD_OUT_SIZES = {
    Group.POLICY: 8,
    Group.TASK: 7,
    Group.UNANSWERABLE: 5,
    Group.MULTI_TURN: 4,
    Group.MESSY: 3,
    Group.CONSISTENCY: 3,
}


def choose_held_out(cases: Sequence[Case]) -> list[str]:
    """Pick cases by a hash of the seed and the id.

    Both cases of a pair go to the same side. A group that has pairs holds out at least one.
    """
    chosen: list[str] = []
    for group, size in HELD_OUT_SIZES.items():
        units: dict[str, list[str]] = defaultdict(list)
        for case in cases:
            if case.group == group:
                units[case.pair.id if case.pair else case.id].append(case.id)
        ranked = sorted(
            units, key=lambda u: hashlib.sha256(f"{HELD_OUT_SEED}:{u}".encode()).hexdigest()
        )
        first_pair = [unit for unit in ranked if len(units[unit]) > 1][:1]
        ranked.sort(key=lambda unit: unit not in first_pair)  # Keeps the order of the others.
        picked: list[str] = []
        for unit in ranked:
            if len(picked) + len(units[unit]) <= size:
                picked += units[unit]
        if len(picked) != size:
            raise ValueError(f"cannot hold out {size} {group} cases")
        chosen += sorted(picked)
    return chosen


def load_held_out(folder: Path = GOLDEN) -> list[str]:
    return (folder / "held_out.txt").read_text(encoding="utf-8").split()
