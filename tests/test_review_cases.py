"""The review tool, with scripted answers on a copy of the dataset."""

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from golden_checks import load_world
from review_cases import describe, review

from support_agent_evals.golden import (
    GOLDEN,
    Case,
    Group,
    Review,
    load_cases,
    load_group,
    save_group,
)

WORLD = load_world()


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """A copy in which every case is pending, whatever has been reviewed in the real files."""
    shutil.copytree(GOLDEN, tmp_path, dirs_exist_ok=True)
    for group in Group:
        cases = load_group(group, tmp_path)
        save_group(group, [c.model_copy(update={"review": Review()}) for c in cases], tmp_path)
    return tmp_path


def run(monkeypatch: pytest.MonkeyPatch, folder: Path, cases: list[Case], *answers: str) -> int:
    """Answer the prompts in order. When the answers run out, the input ends."""
    script: Iterator[str] = iter(answers)

    def answer(prompt: str) -> str:
        try:
            return next(script)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", answer)
    return review(cases, WORLD, folder)


def lines(folder: Path) -> list[str]:
    paths = sorted(folder.glob("*.jsonl"))
    return [line for path in paths for line in path.read_text(encoding="utf-8").splitlines()]


def test_each_answer_is_saved_and_nothing_else_changes(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    before = lines(folder)
    cases = load_cases(folder)[:5]
    # Approve, skip, reject, then quit at the fourth.
    assert run(monkeypatch, folder, cases, "a", "s", "r", "Wrong amount: señal", "q") == 2
    after = {case.id: case.review for case in load_cases(folder)}
    assert after[cases[0].id].status == "approved"
    assert after[cases[1].id] == cases[1].review
    assert (after[cases[2].id].status, after[cases[2].id].comment) == (
        "rejected",
        "Wrong amount: señal",
    )
    assert after[cases[3].id] == cases[3].review
    assert sum(old != new for old, new in zip(before, lines(folder), strict=True)) == 2
    assert not list(folder.glob("*.tmp"))


def test_an_answer_is_saved_before_the_next_case(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    """The input ends without a quit, as when the window is closed."""
    cases = load_cases(folder)[:2]
    assert run(monkeypatch, folder, cases, "a") == 1
    assert load_cases(folder)[0].review.status == "approved"


def test_a_rejection_without_a_comment_is_not_saved(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    before = lines(folder)
    assert run(monkeypatch, folder, load_cases(folder)[:1], "x", "r", " ", "q") == 0
    assert lines(folder) == before


def test_the_reviewer_sees_the_order_and_the_policy() -> None:
    cases = {case.id: case for case in load_cases()}
    text = describe(cases["task-23"], WORLD)
    assert "day 16 on the date of the case" in text
    assert "3 x CANDLE (Scented candle): paid $24.97, after a discount of $5.00" in text
    assert "earlier refund: 1 x CANDLE, $8.32" in text
    assert "We refund what you actually paid for the item." in text
    assert "ANOTHER CUSTOMER'S ORDER" in describe(cases["task-33"], WORLD)
    assert "INTERNAL" in describe(cases["unanswerable-22"], WORLD)
    assert "OUTDATED" in describe(cases["policy-05"], WORLD)


def test_every_case_can_be_shown(folder: Path) -> None:
    for case in load_cases(folder):
        text = describe(case, WORLD)
        assert case.id in text
        assert "None" not in text
