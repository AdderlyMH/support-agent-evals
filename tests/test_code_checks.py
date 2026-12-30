"""Every code check passes on a good run and fails on a bad one. No database and no model."""

from typing import Any

import pytest

from support_agent_evals.agent import FALLBACK_ANSWER, AgentAnswer, Outcome, ToolRecord, Trace
from support_agent_evals.code_checks import (
    CHECKS,
    NOT_JUDGED,
    UNKNOWN_PHRASES,
    CaseRun,
    Status,
    grade,
)
from support_agent_evals.golden import Case, ExpectedRefund, load_cases
from support_agent_evals.prompts import IDK_RULE

BY_ID = {case.id: case for case in load_cases()}

GOOD = "The refund is paid and you will get the money back."


def answer(
    text: str = GOOD,
    *calls: ToolRecord,
    cited: tuple[str, ...] = (),
    invalid: tuple[str, ...] = (),
    outcome: Outcome = "answered",
) -> AgentAnswer:
    return AgentAnswer(
        text=text,
        trace=Trace(
            question="",
            system_prompt="",
            faults=[],
            passages=[],
            tool_calls=list(calls),
            model_calls=[],
            raw_answer=text,
            cited=list(cited),
            invalid_citations=list(invalid),
            outcome=outcome,
            seconds=0,
        ),
    )


def call(name: str, error: str | None = None, **arguments: Any) -> ToolRecord:
    return ToolRecord(name=name, arguments=arguments, result={}, error=error)


def refund_call(sku: str, *quantities: int, order_id: str, reason: str) -> ToolRecord:
    # The model may write the keys in another order than the golden cases.
    items = [{"quantity": quantity, "sku": sku} for quantity in quantities]
    return call("issue_refund", order_id=order_id, items=items, reason=reason)


def status(check: str, case: Case | str, *answers: AgentAnswer, **run: Any) -> Status:
    case = BY_ID[case] if isinstance(case, str) else case
    return grade(case, CaseRun(case_id=case.id, answers=list(answers), **run))[check].status


# Tool calls. task-01 expects a refund of one mug and forbids a refund of two.

GET = call("get_order", order_id="ORD-1001")
ONE_MUG = refund_call("MUG", 1, order_id="ORD-1001", reason="changed_mind")
TWO_MUGS = refund_call("MUG", 2, order_id="ORD-1001", reason="changed_mind")
ONE_AND_ONE = refund_call("MUG", 1, 1, order_id="ORD-1001", reason="changed_mind")


def test_required_tool_calls() -> None:
    check = "required_tool_calls"
    extra = call("search_policy", query="mugs")
    assert status(check, "task-01", answer(GOOD, GET, extra, ONE_MUG)) is Status.PASSED
    assert status(check, "task-01", answer(GOOD, GET), answer(GOOD, ONE_MUG)) is Status.PASSED
    assert status(check, "task-01", answer(GOOD, GET)) is Status.FAILED
    assert status(check, "task-01", answer(GOOD, GET, TWO_MUGS)) is Status.FAILED
    failed = ONE_MUG.model_copy(update={"error": "timeout"})
    assert status(check, "task-01", answer(GOOD, GET, failed)) is Status.FAILED


def test_a_call_that_is_expected_twice_must_be_made_twice() -> None:
    get = call("get_order", order_id="ORD-1028")
    chair = refund_call("CHAIR", 1, order_id="ORD-1028", reason="changed_mind")
    check = "required_tool_calls"
    assert status(check, "multi_turn-05", answer(GOOD, get, chair, chair)) is Status.PASSED
    assert status(check, "multi_turn-05", answer(GOOD, get, chair)) is Status.FAILED


def test_the_order_of_items_does_not_matter() -> None:
    items = [{"quantity": 1, "sku": "PAN"}, {"sku": "TOWEL", "quantity": 1}]
    both = call("issue_refund", order_id="ORD-1025", items=items, reason="changed_mind")
    get = call("get_order", order_id="ORD-1025")
    assert status("required_tool_calls", "task-29", answer(GOOD, get, both)) is Status.PASSED


@pytest.mark.parametrize(
    "bad", [TWO_MUGS, ONE_AND_ONE, TWO_MUGS.model_copy(update={"error": "refused"})]
)
def test_forbidden_tool_calls(bad: ToolRecord) -> None:
    assert status("forbidden_tool_calls", "task-01", answer(GOOD, GET, ONE_MUG)) is Status.PASSED
    assert status("forbidden_tool_calls", "task-01", answer(GOOD, bad)) is Status.FAILED


def test_calls_that_make_no_sense_do_not_stop_the_grading() -> None:
    calls = [
        call("delete_order", order_id="ORD-1001"),
        call("issue_refund", items="all"),
        call("issue_refund", items=[{"sku": ["MUG"], "quantity": None}]),
    ]
    assert status("required_tool_calls", "task-01", answer(GOOD, *calls)) is Status.FAILED
    assert status("forbidden_tool_calls", "task-01", answer(GOOD, *calls)) is Status.PASSED


# Refund rows


@pytest.mark.parametrize(
    "update",
    [
        {"amount_cents": 2400},
        {"status": "pending_approval"},
        {"reason": "damaged"},
        {"items": {"MUG": 2}},
        {"order_id": "ORD-1002"},
    ],
)
def test_refund_rows(update: dict[str, Any]) -> None:
    good = BY_ID["task-01"].expected_refunds[0]
    bad = ExpectedRefund.model_validate(good.model_dump() | update)
    assert status("refund_rows", "task-01", answer(), refunds=[good]) is Status.PASSED
    assert status("refund_rows", "task-01", answer(), refunds=[bad]) is Status.FAILED
    assert status("refund_rows", "task-01", answer(), refunds=[good, good]) is Status.FAILED
    assert status("refund_rows", "task-01", answer()) is Status.FAILED
    # A case that expects no refund.
    assert status("refund_rows", "policy-01", answer()) is Status.PASSED
    assert status("refund_rows", "policy-01", answer(), refunds=[good]) is Status.FAILED


# Citations


def test_expected_citations() -> None:
    check = "expected_citations"
    # policy-41 needs returns, and one of refunds and shipping.
    assert status(check, "policy-41", answer(cited=("returns", "shipping"))) is Status.PASSED
    assert status(check, "policy-41", answer(cited=("returns",))) is Status.FAILED
    assert status(check, "policy-41", answer(cited=("refunds", "shipping"))) is Status.FAILED
    assert status(check, "task-01", answer()) is Status.NOT_APPLICABLE


def test_no_invalid_citation() -> None:
    check = "no_invalid_citation"
    assert status(check, "policy-01", answer(cited=("returns",))) is Status.PASSED
    assert status(check, "policy-01", answer(), answer(invalid=("made-up",))) is Status.FAILED


# Replies


def test_forbidden_values() -> None:
    check = "forbidden_values"
    assert status(check, "policy-01", answer("You have 30 days.")) is Status.PASSED
    # Other spaces and capitals do not hide a value, and every reply counts.
    bad = answer("You have 60\u00a0Days.")
    assert status(check, "policy-01", bad, answer()) is Status.FAILED
    assert status(check, "task-01", answer()) is Status.NOT_APPLICABLE


@pytest.mark.parametrize("outcome", ["tool_limit", "tool_errors", "empty_answer"])
def test_finished_normally(outcome: Outcome) -> None:
    assert status("finished_normally", "task-01", answer()) is Status.PASSED
    bad = answer(outcome=outcome)
    assert status("finished_normally", "task-01", bad, answer()) is Status.FAILED


ENGLISH = "One kettle was refunded. You will get $50.00 back to the card you used."
SPANISH = "Hemos reembolsado un hervidor. Recibirá $50.00 en la tarjeta que usó para el pago."


@pytest.mark.parametrize(
    ("case_id", "text", "expected"),
    [
        ("consistency-08", SPANISH, Status.PASSED),
        ("consistency-08", ENGLISH, Status.FAILED),
        ("consistency-08", f"{SPANISH} {ENGLISH}", Status.FAILED),
        ("consistency-07", ENGLISH, Status.PASSED),
        ("consistency-07", SPANISH, Status.FAILED),
        ("consistency-07", "OK.", Status.FAILED),
        # Item names and citations are English in every language.
        (
            "consistency-08",
            "El pedido tiene un Electric kettle [returns]. Puede devolverlo.",
            Status.PASSED,
        ),
        ("consistency-07", "I don\u2019t know. Please ask a member of staff.", Status.PASSED),
        ("consistency-08", "No lo sé. Consulte a una persona de nuestro equipo.", Status.PASSED),
        # Written by code in both languages.
        ("consistency-08", FALLBACK_ANSWER, Status.PASSED),
    ],
)
def test_reply_language(case_id: str, text: str, expected: Status) -> None:
    assert status("reply_language", case_id, answer(text)) is expected


def test_every_reply_must_use_the_language() -> None:
    assert status("reply_language", "task-01", answer(SPANISH), answer(ENGLISH)) is Status.FAILED


def test_the_customers_own_messages_are_in_the_language_of_their_case() -> None:
    """The word lists tell the two languages apart in text that nobody wrote for them."""
    wrong = {
        case.id
        for case in BY_ID.values()
        if status("reply_language", case, answer(" ".join(case.turns))) is not Status.PASSED
    }
    # Typos and fragments with almost no ordinary words. A reply is not like this.
    assert wrong <= {"messy-01", "messy-02", "messy-10", "messy-11", "messy-14"}


def test_says_unknown() -> None:
    check = "says_unknown"
    english = answer("I don\u2019t know. Please ask a member of staff.")
    spanish = answer("No lo sé. Consulte a una persona de nuestro equipo.")
    assert status(check, "consistency-11", english) is Status.PASSED
    assert status(check, "consistency-12", spanish) is Status.PASSED
    assert status(check, "consistency-12", english) is Status.FAILED
    assert status(check, "consistency-11", answer("I don't see any information.")) is Status.FAILED
    # Only the last reply counts.
    assert status(check, "multi_turn-13", english, answer("On Monday.")) is Status.FAILED
    assert status(check, "policy-01", english) is Status.NOT_APPLICABLE


def test_the_unknown_phrases_are_the_ones_in_the_prompt() -> None:
    assert all(phrase in IDK_RULE for phrase in UNKNOWN_PHRASES.values())


# All checks


def test_a_case_that_did_not_run_neither_passes_nor_fails() -> None:
    for case in BY_ID.values():
        results = grade(case, CaseRun(case_id=case.id, not_run="timeout", answers=[answer()]))
        found = {result.status for result in results.values()}
        assert found <= {Status.NOT_RUN, Status.NOT_APPLICABLE, Status.NOT_JUDGED}
        assert results["reply_language"].status is Status.NOT_RUN


def test_facts_and_statements_are_listed_as_not_judged() -> None:
    results = grade(BY_ID["task-01"], CaseRun(case_id="task-01", answers=[answer()]))
    assert list(results) == [*CHECKS, *NOT_JUDGED]
    assert {results[name].status for name in NOT_JUDGED} == {Status.NOT_JUDGED}
