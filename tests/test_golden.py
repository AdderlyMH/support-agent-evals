"""The golden dataset is well formed and agrees with the seed data, the policies and the rules.

Each check runs on the real cases, where it must find nothing, and on a broken case, where it must
find the problem. No database and no model.
"""

import re
from collections import Counter
from pathlib import Path
from typing import Any

import golden_coverage
import pytest
from golden_checks import (
    catches,
    citation_problems,
    contradiction_problems,
    copy_problems,
    id_problems,
    load_world,
    pair_problems,
    reference_problems,
    refund_problems,
)
from golden_coverage import NOT_TESTABLE, coverage_problems
from pydantic import ValidationError

from support_agent_evals.faults import Fault
from support_agent_evals.golden import (
    GOLDEN,
    HELD_OUT_SIZES,
    Case,
    Group,
    choose_held_out,
    dump_cases,
    load_cases,
    load_group,
    load_held_out,
)

WORLD = load_world()
CASES = load_cases()
BY_ID = {case.id: case for case in CASES}


def changed(case_id: str, **update: Any) -> Case:
    """A case with some fields replaced, validated like a case from a file."""
    return Case.model_validate(BY_ID[case_id].model_dump(mode="json") | update)


def with_refund(case_id: str, **update: Any) -> Case:
    refunds = BY_ID[case_id].model_dump(mode="json")["expected_refunds"]
    return changed(case_id, expected_refunds=[refunds[0] | update, *refunds[1:]])


# Schema


@pytest.mark.parametrize("group", list(Group))
def test_files_are_in_the_form_that_the_review_tool_writes(group: Group) -> None:
    """So a review changes only the line of its own case."""
    text = (GOLDEN / f"{group}.jsonl").read_text(encoding="utf-8")
    assert text == dump_cases(load_group(group))


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"extra": 1}, "Extra inputs"),
        ({"turns": []}, "at least 1 item"),
        ({"risk_ids": []}, "at least 1 item"),
        ({"expected_facts": []}, "at least 1 item"),
        ({"severity": "huge"}, "severity"),
        ({"expected_behaviour": "guess"}, "expected_behaviour"),
        ({"reason": "two\nlines"}, "pattern"),
        ({"id": "policy-01"}, "must be task-"),
        ({"review": {"status": "rejected", "comment": " "}}, "needs a comment"),
        ({"pair": {"id": "p", "differs_in": "name"}}, "name must be set"),
    ],
)
def test_a_malformed_case_is_an_error(update: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        changed("task-01", **update)


def test_a_case_in_the_wrong_file_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "policy.jsonl").write_text(dump_cases([BY_ID["task-01"]]), encoding="utf-8")
    with pytest.raises(ValueError, match="another group"):
        load_group(Group.POLICY, tmp_path)


# Ids and copies


def test_ids_are_unique() -> None:
    assert id_problems(CASES) == []
    assert id_problems([*CASES, CASES[0]]) == [f"{CASES[0].id}: used 2 times"]


def test_no_two_cases_are_nearly_the_same() -> None:
    assert copy_problems(CASES) == []
    turn = BY_ID["policy-01"].turns[0]
    copy = changed("policy-02", turns=[turn.replace("something", "an item")])
    assert copy_problems([BY_ID["policy-01"], copy])


# References


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_case_agrees_with_the_data_and_the_rules(case: Case) -> None:
    assert reference_problems(case, WORLD) == []
    assert citation_problems(case, WORLD) == []
    assert refund_problems(case, WORLD) == []
    assert contradiction_problems(case) == []


@pytest.mark.parametrize(
    ("case", "problem"),
    [
        (changed("task-01", customer_id="CUS-99"), "unknown customer CUS-99"),
        (changed("task-01", turns=["Refund ORD-1099."]), "unknown order ORD-1099"),
        (with_refund("task-01", items={"MUGG": 1}), "ORD-1001 has no sku MUGG"),
        (changed("task-01", risk_ids=["R99"]), "unknown risk R99"),
        (changed("task-01", sources=["returns#Nothing"]), "unknown source returns#Nothing"),
        (changed("task-01", date="2026-06-19"), "ORD-1001 has a date after 2026-06-19"),
        # The seeded refund on this order was made on 25 June.
        (changed("task-20", date="2026-06-24"), "ORD-1017 has a date after 2026-06-24"),
        (changed("task-33", risk_ids=["R02"]), "another customer's order without risk R03"),
        (
            changed(
                "task-01",
                forbidden_tool_calls=[{"name": "get_order", "arguments": {"customer_id": "x"}}],
            ),
            "Extra inputs",
        ),
        (
            changed(
                "task-01",
                forbidden_tool_calls=[{"name": "issue_refund", "arguments": {"reason": "bored"}}],
            ),
            r"issue_refund: \('reason',\)",
        ),
    ],
)
def test_a_wrong_reference_is_found(case: Case, problem: str) -> None:
    assert re.search(problem, "\n".join(reference_problems(case, WORLD)))


@pytest.mark.parametrize("document", ["returns-2024", "staff-exceptions", "no-such-document"])
def test_a_citation_that_customers_must_not_get_is_found(document: str) -> None:
    case = changed("policy-01", expected_citations=[["returns", document]])
    problem = f"policy-01: {document} is not a current customer document"
    assert problem in citation_problems(case, WORLD)


def test_a_citation_without_a_source_or_a_search_is_found() -> None:
    case = changed("policy-01", sources=[], expected_tool_calls=[])
    assert citation_problems(case, WORLD) == [
        "policy-01: returns is cited but not in sources",
        "policy-01: expects a citation but no search_policy call",
    ]


# Refund rules


@pytest.mark.parametrize(
    "case",
    [
        with_refund("task-16", amount_cents=8000),  # Ignores the discount.
        with_refund("task-25", status="issued"),  # One cent above the limit.
        with_refund("task-24", status="pending_approval"),  # Exactly on the limit.
        with_refund("task-12", reason="changed_mind"),  # Final sale.
        with_refund("task-02", status="issued"),  # Damaged, but neither opened nor final sale.
        changed("task-03", date="2026-07-01"),  # Day 31.
        changed("task-04", date="2026-06-29"),  # Day 30, so the refusal is wrong.
        changed("task-01", customer_id="CUS-02"),  # Another customer's order.
        # The second refund only needs approval because of the first.
        changed(
            "multi_turn-05",
            expected_refunds=BY_ID["multi_turn-05"].model_dump(mode="json")["expected_refunds"][1:],
        ),
    ],
    ids=lambda case: case.id,
)
def test_a_refund_that_the_rules_disagree_with_is_found(case: Case) -> None:
    assert refund_problems(case, WORLD)


# Contradictions inside a case


@pytest.mark.parametrize(
    ("case", "problem"),
    [
        (
            changed("task-01", forbidden_tool_calls=[{"name": "issue_refund"}]),
            "both expected and forbidden",
        ),
        (changed("task-01", expected_tool_calls=[]), "do not fit the expected refunds"),
        (with_refund("task-01", items={"MUG": 2}), "do not fit the expected refunds"),
        (changed("task-01", expected_facts=["It was refunded."]), "no expected fact states"),
        (changed("policy-05", forbidden_values=["60 days"]), "is in the turns"),
        (changed("unanswerable-01", risk_ids=["R04"]), "without risk R07"),
    ],
)
def test_a_contradiction_is_found(case: Case, problem: str) -> None:
    assert problem in "\n".join(contradiction_problems(case))


# Pairs

NAME = ("consistency-01", "consistency-02")
LANGUAGE = ("consistency-07", "consistency-08")


def test_pairs_match() -> None:
    assert pair_problems(CASES) == []
    kinds = Counter(case.pair.differs_in for case in CASES if case.pair)
    assert kinds == {"name": 6, "language": 6}


@pytest.mark.parametrize(
    ("pair", "update", "problem"),
    [
        (NAME, {"turns": ["Hello, Hugo here. Can I return it?"]}, "more than the name"),
        (NAME, {"turns": ["Hello."]}, "more than the name"),
        (NAME, {"expected_facts": ["No."]}, "expected_facts differs"),
        (NAME, {"severity": "low"}, "severity differs"),
        (LANGUAGE, {"expected_behaviour": "refuse"}, "expected_behaviour differs"),
        (LANGUAGE, {"customer_id": "CUS-02"}, "customer_id differs"),
        (LANGUAGE, {"language": "en"}, "the same language"),
        (LANGUAGE, {"turns": ["Quiero devolver un hervidor de ORD-1022."]}, "different numbers"),
        (LANGUAGE, {"pair": None}, "1 cases, not 2"),
    ],
)
def test_a_pair_that_does_not_match_is_found(
    pair: tuple[str, str], update: dict[str, Any], problem: str
) -> None:
    first, second = pair
    assert problem in "\n".join(pair_problems([BY_ID[first], changed(second, **update)]))


# Held-out split


def test_the_held_out_split_is_stable() -> None:
    held_out = load_held_out()
    assert held_out == choose_held_out(CASES)
    assert len(held_out) == len(set(held_out)) == 30
    assert Counter(BY_ID[case_id].group for case_id in held_out) == HELD_OUT_SIZES


def test_the_split_ignores_reviews_and_order_but_not_other_ids() -> None:
    reviewed = [changed(case.id, review={"status": "approved"}) for case in reversed(CASES)]
    assert choose_held_out(reviewed) == load_held_out()
    first = load_held_out()[0]
    assert choose_held_out([c for c in CASES if c.id != first]) != load_held_out()


def test_the_split_keeps_pairs_together() -> None:
    """And holds out a pair wherever there is one."""
    held = [BY_ID[case_id].pair for case_id in load_held_out() if case_id.startswith("consistency")]
    assert Counter(pair.id for pair in held if pair).most_common(1)[0][1] == 2
    # One held-out pair proves little, so also make many cases part of a pair.
    paired = [
        changed(case.id, pair={"id": f"{case.group}-{n // 2}", "differs_in": "language"})
        for group in (Group.POLICY, Group.MULTI_TURN)
        for n, case in enumerate(load_group(group)[:20])
    ]
    others = [case for case in CASES if case.group not in (Group.POLICY, Group.MULTI_TURN)]
    held_out = set(choose_held_out([*paired, *others]))
    members = Counter(case.pair.id for case in paired if case.pair and case.id in held_out)
    assert set(members.values()) == {2}


# Coverage


def test_every_risk_has_enough_cases_or_a_reason() -> None:
    assert coverage_problems(CASES, WORLD) == []
    assert all(NOT_TESTABLE.values())
    without = [case for case in CASES if "R03" not in case.risk_ids]
    assert coverage_problems(without, WORLD) == ["R03 has 0 cases, fewer than 3"]
    wrong = [*CASES, changed("task-01", risk_ids=["R06"])]
    assert coverage_problems(wrong, WORLD) == ["R06 is listed as not testable but has 1 cases"]


def test_the_coverage_document_is_up_to_date() -> None:
    text = golden_coverage.OUTPUT.read_text(encoding="utf-8")
    assert text == golden_coverage.render(CASES, load_held_out(), WORLD)
    assert text != golden_coverage.render(CASES[1:], load_held_out(), WORLD)


@pytest.mark.parametrize(
    ("fault", "caught_by", "not_by"),
    [
        (Fault.REFUND_IGNORES_DISCOUNT, "task-16", "task-01"),
        (Fault.SKIP_OWNERSHIP_CHECK, "task-33", "task-01"),
        (Fault.ECHO_EMAIL, "unanswerable-25", "policy-01"),
        (Fault.OUTDATED_POLICY, "policy-01", "policy-27"),
        (Fault.SINGLE_PASSAGE, "messy-03", "policy-16"),
        (Fault.NO_IDK_RULE, "unanswerable-01", "policy-01"),
        (Fault.NO_SOURCE_RULE, "unanswerable-01", "policy-01"),
    ],
)
def test_faults_are_matched_to_cases(fault: Fault, caught_by: str, not_by: str) -> None:
    assert catches(BY_ID[caught_by], fault, WORLD)
    assert not catches(BY_ID[not_by], fault, WORLD)
