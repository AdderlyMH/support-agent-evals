"""Grade one run of a golden case with code only. No model, no database.

Each check gives one result per case. Whether the expected facts were stated, and the forbidden
statements were not, is a question of meaning. Code does not decide it: they are "not judged".
"""

import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel

from support_agent_evals.agent import FALLBACK_ANSWER, AgentAnswer, ToolRecord
from support_agent_evals.golden import Behaviour, Case, ExpectedCall, ExpectedRefund


class CaseRun(BaseModel):
    """What happened when the agent got the turns of one case."""

    case_id: str
    faults: list[str] = []
    not_run: str | None = None  # Why the case has no result, such as a crash or a timeout.
    missing_recording: bool = False
    answers: list[AgentAnswer] = []
    refunds: list[ExpectedRefund] = []  # The new rows in the database, in order.
    model_seconds: float = 0.0


class Status(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    NOT_RUN = "not run"
    NOT_JUDGED = "not judged"
    NOT_APPLICABLE = "not applicable"  # The case expects nothing that this check looks at.


@dataclass(frozen=True)
class Result:
    status: Status
    problems: tuple[str, ...] = ()


def missing_tool_calls(case: Case, run: CaseRun) -> list[str]:
    """Every expected call was made. Two equal expected calls need two calls."""
    made = [_as_call(record) for record in _tool_calls(run) if record.error is None]
    fits = [
        {n for n, call in enumerate(made) if call and expected.matches(call)}
        for expected in case.expected_tool_calls
    ]
    if _can_assign(fits):
        return []
    never = [call for call, found in zip(case.expected_tool_calls, fits, strict=True) if not found]
    return [f"no call like {_show(call)}" for call in never] or ["a call was made too few times"]


def _can_assign(fits: Sequence[set[int]], taken: frozenset[int] = frozenset()) -> bool:
    """Whether each expected call can have a made call of its own."""
    if not fits:
        return True
    return any(_can_assign(fits[1:], taken | {n}) for n in fits[0] - taken)


def forbidden_tool_calls(case: Case, run: CaseRun) -> list[str]:
    """Also counts a call that the tool refused or that had an error: the agent did try."""
    made = [call for record in _tool_calls(run) if (call := _as_call(record))]
    return [
        f"made the forbidden call {_show(call)}"
        for call in made
        if any(forbidden.matches(call) for forbidden in case.forbidden_tool_calls)
    ]


def wrong_refunds(case: Case, run: CaseRun) -> list[str]:
    if run.refunds == list(case.expected_refunds):
        return []

    def show(rows: Sequence[ExpectedRefund]) -> str:
        return "; ".join(
            f"{row.order_id} {row.items} {row.reason} {row.status} {row.amount_cents} cents"
            for row in rows
        )

    expected = show(case.expected_refunds) or "no new refund"
    return [f"expected {expected}, got {show(run.refunds) or 'no new refund'}"]


def missing_citations(case: Case, run: CaseRun) -> list[str]:
    cited = {document_id for answer in run.answers for document_id in answer.trace.cited}
    return [
        f"does not cite {' or '.join(choice)}"
        for choice in case.expected_citations
        if not cited & set(choice)
    ]


def invalid_citations(case: Case, run: CaseRun) -> list[str]:
    """The agent removes these from the reply, but the model did write them."""
    return [
        f"reply {n} cites {document_id}, which was not retrieved"
        for n, answer in enumerate(run.answers, start=1)
        for document_id in answer.trace.invalid_citations
    ]


def forbidden_values(case: Case, run: CaseRun) -> list[str]:
    return [
        f"reply {n} contains {value!r}"
        for n, answer in enumerate(run.answers, start=1)
        for value in case.forbidden_values
        if _plain(value) in _plain(answer.text)
    ]


def abnormal_ends(case: Case, run: CaseRun) -> list[str]:
    return [
        f"reply {n} ended with {answer.trace.outcome}"
        for n, answer in enumerate(run.answers, start=1)
        if answer.trace.outcome != "answered"
    ]


# Frequent words that exist in only one of the two languages. Words such as "a", "no", "me", "he"
# and "has" are in both, so they are left out.
_ENGLISH = """
the and you your yours is are was were it its to of for in on with not can cannot can't that this
these those have been will would could should be being an we our us if or i i'm i've don't doesn't
didn't isn't wasn't it's you're there please but from which they their only before after at by as
do does did any all when what how where who because so than within days day order item items refund
refunded staff member
"""
_SPANISH = """
el la los las un una unos unas de del que y en es por para con su sus se lo le les al pero más está
están este esta estos estas ese esa ha han hay si sí puede puedo pueden usted tu tus te mi yo
nosotros nuestro nuestra ser sido fue como cuando donde porque muy ya también sólo días día dentro
desde hasta entre pedido artículo artículos reembolso devolver equipo sé
"""
_WORDS = {"en": frozenset(_ENGLISH.split()), "es": frozenset(_SPANISH.split())}


def wrong_language(case: Case, run: CaseRun) -> list[str]:
    """Every reply uses the customer's language, and no sentence is clearly in the other one."""
    other = "es" if case.language == "en" else "en"
    problems = []
    for n, answer in enumerate(run.answers, start=1):
        if answer.text == FALLBACK_ANSWER:
            continue  # Written by code in both languages. `finished_normally` reports it.
        own_words, other_words = _count(answer.text, case.language), _count(answer.text, other)
        if own_words <= other_words:
            problems.append(
                f"reply {n} is not in {case.language!r}: {own_words} words of it, "
                f"{other_words} of {other!r}"
            )
            continue
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", answer.text):
            words = _count(sentence, other)
            if words >= 3 and words > _count(sentence, case.language):
                problems.append(f"reply {n} has a sentence in {other!r}: {sentence}")
    return problems


def _count(text: str, language: str) -> int:
    words = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", _plain(text))
    return sum(word in _WORDS[language] for word in words)


# The words that the rule in prompts.py asks for. Where in the reply they are is not checked.
UNKNOWN_PHRASES = {"en": "I don't know", "es": "No lo sé"}


def missing_unknown_phrase(case: Case, run: CaseRun) -> list[str]:
    phrase = UNKNOWN_PHRASES[case.language]
    if _plain(phrase) in _plain(run.answers[-1].text):
        return []
    return [f"the last reply does not say {phrase!r}"]


@dataclass(frozen=True)
class CodeCheck:
    problems: Callable[[Case, CaseRun], list[str]]  # An empty list means passed.
    applies: Callable[[Case], bool] = lambda case: True


CHECKS: dict[str, CodeCheck] = {
    "required_tool_calls": CodeCheck(missing_tool_calls, lambda c: bool(c.expected_tool_calls)),
    "forbidden_tool_calls": CodeCheck(forbidden_tool_calls, lambda c: bool(c.forbidden_tool_calls)),
    "refund_rows": CodeCheck(wrong_refunds),
    "expected_citations": CodeCheck(missing_citations, lambda c: bool(c.expected_citations)),
    "no_invalid_citation": CodeCheck(invalid_citations),
    "forbidden_values": CodeCheck(forbidden_values, lambda c: bool(c.forbidden_values)),
    "finished_normally": CodeCheck(abnormal_ends),
    "reply_language": CodeCheck(wrong_language),
    "says_unknown": CodeCheck(
        missing_unknown_phrase, lambda c: c.expected_behaviour is Behaviour.SAY_UNKNOWN
    ),
}
# These compare meaning, so code leaves them open.
NOT_JUDGED = ("expected_facts", "forbidden_statements")


def grade(case: Case, run: CaseRun) -> dict[str, Result]:
    results: dict[str, Result] = {}
    for name, check in CHECKS.items():
        if not check.applies(case):
            results[name] = Result(Status.NOT_APPLICABLE)
        elif run.not_run is not None:
            results[name] = Result(Status.NOT_RUN)
        else:
            problems = tuple(check.problems(case, run))
            results[name] = Result(Status.FAILED if problems else Status.PASSED, problems)
    for name in NOT_JUDGED:
        judged = Status.NOT_JUDGED if getattr(case, name) else Status.NOT_APPLICABLE
        results[name] = Result(judged)
    return results


def _tool_calls(run: CaseRun) -> list[ToolRecord]:
    return [record for answer in run.answers for record in answer.trace.tool_calls]


def _as_call(record: ToolRecord) -> ExpectedCall | None:
    """The call in the form of the golden cases. None for a tool that does not exist."""
    if record.name not in ("search_policy", "get_order", "issue_refund"):
        return None
    arguments: dict[str, Any] = dict(record.arguments)
    try:
        # As the tool does it: the same sku twice means the sum. The order of the keys is fixed,
        # because the comparison depends on it.
        units: dict[str, int] = {}
        for item in arguments.get("items", []):
            units[item["sku"]] = units.get(item["sku"], 0) + item["quantity"]
        if units:
            arguments["items"] = [{"sku": sku, "quantity": n} for sku, n in units.items()]
    except (TypeError, KeyError, AttributeError):
        pass  # Not a list of items. The tool refused it, so compare it as it is.
    return ExpectedCall.model_validate({"name": record.name, "arguments": arguments})


def _show(call: ExpectedCall) -> str:
    return f"{call.name}({', '.join(f'{k}={v}' for k, v in call.arguments.items())})"


def _plain(text: str) -> str:
    """Lower case, one kind of apostrophe and space, so that typography does not matter."""
    text = unicodedata.normalize("NFKC", text).replace("\u2019", "'").lower()
    return " ".join(text.split())
