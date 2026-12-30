"""The comparison with the baseline and the report. No database and no model."""

from datetime import date

import pytest
from eval_report import CaseResult, Results, changed_verdicts, compare, render, wilson

from support_agent_evals.code_checks import CHECKS, NOT_JUDGED, CaseRun, Status
from support_agent_evals.golden import load_cases

BY_ID = {case.id: case for case in load_cases()}
PASSED, FAILED = Status.PASSED, Status.FAILED


def result(not_run: str | None = None, **checks: Status) -> CaseResult:
    """A case that passes every check, apart from the given ones."""
    usual = PASSED if not_run is None else Status.NOT_RUN
    return CaseResult(
        not_run=not_run,
        checks=dict.fromkeys(CHECKS, usual) | dict.fromkeys(NOT_JUDGED, Status.NOT_JUDGED) | checks,
        problems={name: ("a problem",) for name, status in checks.items() if status is FAILED},
        replies=["The refund is paid."],
    )


def blocking(before: CaseResult | None, now: CaseResult, missing: bool = False) -> list[str]:
    run = CaseRun(case_id="task-01", not_run=now.not_run, missing_recording=missing)
    baseline = {"task-01": before} if before else {}
    return compare(baseline, {"task-01": run}, {"task-01": now}).blocking


# Comparison


def test_a_check_that_passed_and_now_fails_blocks() -> None:
    assert blocking(result(), result()) == []
    found = blocking(result(), result(refund_rows=FAILED))
    assert found == ["task-01: refund_rows passed before, now failed. a problem"]


def test_a_known_failure_stays_visible_and_does_not_block() -> None:
    known = result(refund_rows=FAILED)
    run = {"task-01": CaseRun(case_id="task-01")}
    comparison = compare({"task-01": known}, run, {"task-01": known})
    assert comparison.blocking == []
    assert comparison.known == ["task-01: refund_rows: a problem"]
    # A known failure does not hide another one in the same case.
    assert blocking(known, result(refund_rows=FAILED, reply_language=FAILED))
    better = compare({"task-01": known}, run, {"task-01": result()})
    assert (better.blocking, better.fixed) == ([], ["task-01: refund_rows"])


def test_a_missing_recording_always_blocks() -> None:
    gone = result(not_run="no recording")
    assert blocking(result(), gone, missing=True)
    assert blocking(result(refund_rows=FAILED), gone, missing=True)
    assert blocking(gone, gone, missing=True)


def test_a_case_that_ran_before_and_now_does_not_blocks() -> None:
    assert blocking(result(refund_rows=FAILED), result(not_run="crash"))
    assert blocking(result(not_run="timeout"), result(not_run="timeout")) == []


def test_a_check_or_case_cannot_disappear() -> None:
    """For example because somebody removed the expectation from the case."""
    assert blocking(result(), result(expected_citations=Status.NOT_APPLICABLE))
    assert blocking(None, result()) == ["task-01: is not in the baseline"]
    removed = compare({"task-01": result()}, {}, {}).blocking
    assert removed == ["task-01: is in the baseline but is not a case any more"]


# Numbers


@pytest.mark.parametrize(
    ("passed", "total", "expected"),
    # The first two are the examples in docs/evaluation-strategy.md, the third is in ADR 0001.
    [(47, 50, "84% 98%"), (50, 50, "93% 100%"), (10, 10, "72% 100%"), (0, 10, "0% 28%")],
)
def test_wilson(passed: int, total: int, expected: str) -> None:
    low, high = wilson(passed, total)
    assert f"{low:.0%} {high:.0%}" == expected


def test_no_cases_have_no_interval() -> None:
    with pytest.raises(ValueError, match="no cases"):
        wilson(0, 0)


# Report


def report() -> str:
    results = {
        "task-01": result(),
        "task-02": result(refund_rows=FAILED),
        "task-03": result(not_run="timeout"),
        "policy-01": result(expected_citations=FAILED),
    }
    cases = [BY_ID[case_id] for case_id in results]
    saved = Results(date=date(2026, 6, 30), models={"m": "0123456789abcdef"}, cases=results)
    # Reading the file back must not change the report.
    saved = Results.model_validate_json(saved.to_json())
    return render("Baseline", saved, cases, ["policy-01"], {"R01": "Wrong refund", "R99": "Other"})


def test_rates_have_a_sample_size_and_keep_the_splits_apart() -> None:
    text = report()
    # task-03 was not run, so it is in no rate.
    assert "| `refund_rows` | 1 of 2, 50% (9% to 91%) | 1 of 1, 100% (21% to 100%) |" in text
    assert "| task | 1 of 2, 50% (9% to 91%) | no cases |" in text
    assert "| policy | no cases | 0 of 1, 0% (0% to 79%) |" in text
    assert "| R01 Wrong refund | 1 of 2, 50% (9% to 91%) | no cases |" in text
    assert "R99" not in text
    assert "- Cases: 4, of which 1 were not run" in text
    assert "- task-03: timeout" in text
    assert "| `expected_facts` | 4 |" in text


def test_failures_show_the_reply_and_held_out_ones_are_apart() -> None:
    development, held_out = report().split("## Failures: held out")
    assert "### task-02" in development
    assert "- `refund_rows`: a problem" in development
    assert "> **Agent:** The refund is paid." in development
    assert "### policy-01" not in development
    assert "### policy-01" in held_out
    assert "### task-01" not in development + held_out


# A live run next to the baseline


def saved(digest: str = "one", **cases: CaseResult) -> Results:
    named = {name.replace("_", "-"): value for name, value in cases.items()}
    return Results(date=date(2026, 6, 30), models={"m": digest}, cases=named)


def test_every_changed_verdict_is_listed_in_both_directions() -> None:
    before = saved(task_01=result(refund_rows=FAILED), task_02=result(), task_03=result())
    now = saved(
        task_01=result(), task_02=result(reply_language=FAILED), task_03=result(), task_04=result()
    )
    assert changed_verdicts(before, now) == (
        [
            "`task-01`: `refund_rows` was failed, now passed (a problem)",
            "`task-02`: `reply_language` was passed, now failed (a problem)",
            "`task-04`: is not in the baseline",
        ],
        [],
    )
    stopped, _ = changed_verdicts(before, saved(task_03=result(not_run="timeout")))
    assert "`task-03`: `refund_rows` was passed, now not run (timeout)" in stopped


def test_another_reason_for_the_same_failure_is_listed_apart() -> None:
    """The first nightly run paid $100 where the baseline refused. Both are failed."""
    refused, paid = result(refund_rows=FAILED), result(refund_rows=FAILED)
    paid.problems["refund_rows"] = ("paid too much",)
    assert changed_verdicts(saved(task_01=refused), saved(task_01=paid)) == (
        [],
        ["`task-01`: `refund_rows` was: a problem. Now: paid too much"],
    )
    assert changed_verdicts(saved(task_01=refused), saved(task_01=refused)) == ([], [])


def test_only_a_report_with_a_baseline_lists_differences() -> None:
    cases = [BY_ID["task-01"]]
    before, now = saved(task_01=result(refund_rows=FAILED)), saved("two", task_01=result())
    text = render("Nightly", now, cases, [], {}, before)
    assert "The model digests are NOT the same." in text
    assert "Checks with another verdict: 1\n\n- `task-01`: `refund_rows` was failed" in text
    assert "digests are the same" in render("Nightly", before, cases, [], {}, before)
    assert "Different from the baseline" not in render("Baseline", now, cases, [], {})
