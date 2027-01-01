"""The measures and the bar of ADR 0006, on made-up verdicts."""

import re
from pathlib import Path

import calibration
import pytest
from calibration import Pair, at, best_threshold, calibrate, kappa

from support_agent_evals.labels import Verdict

YES, NO, UNSURE = Verdict.YES, Verdict.NO, Verdict.UNSURE


def pairs(**counts: int) -> list[Pair]:
    """`no_yes=2` means two answers that the person fails and the judge passes."""
    return [
        (Verdict(name.split("_")[0]), Verdict(name.split("_")[1]))
        for name, count in counts.items()
        for _ in range(count)
    ]


def test_kappa_by_hand() -> None:
    # Agreement is 35 of 50. By chance: 25/50 * 30/50 + 25/50 * 20/50 = 0.5.
    assert kappa(pairs(yes_yes=20, yes_no=5, no_yes=10, no_no=15)) == pytest.approx(0.4)
    assert kappa(pairs(yes_yes=5, no_no=5)) == pytest.approx(1)
    assert kappa(pairs(yes_no=5, no_yes=5)) == pytest.approx(-1)
    assert kappa(pairs(yes_yes=5)) is None
    assert kappa([]) is None


def test_the_bar_is_met_at_its_edge_and_missed_below() -> None:
    assert calibrate(pairs(no_no=17, no_yes=3, yes_yes=17, yes_no=3)).verdict == "meets the bar"
    assert calibrate(pairs(no_no=16, no_yes=4, yes_yes=20)).verdict == "misses the bar"
    assert calibrate(pairs(no_no=20, yes_yes=16, yes_no=4)).verdict == "misses the bar"
    # Both rates are 85% or more, but with few bad answers kappa is only 0.55.
    rare = calibrate(pairs(no_no=9, no_yes=1, yes_yes=85, yes_no=12))
    assert rare.kappa is not None and rare.kappa < 0.7
    assert rare.verdict == "misses the bar"


def test_too_few_answers_are_not_measured_even_if_all_are_right() -> None:
    assert calibrate(pairs(no_no=10, yes_yes=10)).meets_the_bar
    few = calibrate(pairs(no_no=9, yes_yes=30))
    assert few.verdict == "not measured: only 9 bad answers, 10 are needed"
    assert not few.meets_the_bar
    assert "only 9 good" in calibrate(pairs(no_no=30, yes_yes=9)).verdict


def test_an_unsure_person_is_left_out_and_an_unsure_judge_is_wrong() -> None:
    result = calibrate(pairs(no_no=10, no_unsure=2, yes_yes=10, yes_unsure=1, unsure_yes=3))
    assert (sum(result.caught), len(result.caught)) == (10, 12)
    assert (sum(result.passed), len(result.passed)) == (10, 11)
    assert (result.person_unsure, result.scorer_unsure) == (3, 3)
    assert result.verdict == "misses the bar"  # 10 of 12 is 83%.
    many = calibrate(pairs(no_no=10, yes_yes=10, unsure_yes=6))
    assert "unsure about 6 of 26" in many.verdict
    assert calibrate(pairs(no_no=10, yes_yes=10, unsure_yes=5)).meets_the_bar  # Exactly 20%.


def test_the_row_shows_counts_and_intervals() -> None:
    row = calibrate(pairs(no_no=9, no_yes=1, yes_yes=10)).row("`grounded`")
    assert "9 of 10, 90% (60% to 98%)" in row
    assert "10 of 10, 100% (72% to 100%)" in row


def test_the_threshold_with_the_highest_kappa() -> None:
    scores = [(YES, 1.0), (YES, 0.9), (NO, 0.8), (YES, 0.7), (NO, 0.2)]
    assert best_threshold(scores) == 0.9
    assert (at(0.9, 0.9), at(0.9, 0.89)) == (YES, NO)
    # 0.8 and 0.5 separate these equally well. The strictest is chosen.
    assert best_threshold([(YES, 1.0), (NO, 0.5)]) == 1.0


def test_the_numbers_are_those_of_the_adr() -> None:
    adr = Path(__file__).parents[1] / "docs" / "adr" / "0006-judge-calibration.md"
    text = " ".join(adr.read_text(encoding="utf-8").split())
    assert len(re.findall(r"\| At least 85% \|", text)) == 2
    assert "| At least 0.7 |" in text
    assert "at least 10 bad and 10 good answers" in text
    assert "more than 20% of the answers" in text
    bar = (calibration.MIN_CAUGHT, calibration.MIN_PASSED, calibration.MIN_KAPPA)
    assert bar == (0.85, 0.85, 0.7)
    assert (calibration.MIN_ANSWERS, calibration.MAX_UNSURE) == (10, 0.2)
