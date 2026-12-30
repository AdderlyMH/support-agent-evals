"""Results of an evaluation run: the saved form, the comparison with a baseline, and the report.

Pure functions on saved results. No database and no model. It is not a script.
"""

import datetime as dt
from collections.abc import Callable, Iterable, Mapping, Sequence
from math import sqrt

from pydantic import BaseModel

from support_agent_evals.code_checks import (
    CHECKS,
    NOT_JUDGED,
    CaseRun,
    Result,
    Status,
    grade,
)
from support_agent_evals.golden import Case, Group


class CaseResult(BaseModel):
    not_run: str | None = None
    checks: dict[str, Status]
    problems: dict[str, tuple[str, ...]] = {}  # Only for failed checks.
    replies: list[str] = []
    model_seconds: float = 0.0

    @property
    def passed(self) -> bool:
        return self.not_run is None and Status.FAILED not in self.checks.values()


class Results(BaseModel):
    date: dt.date
    models: dict[str, str]  # Name to digest, as recorded.
    cases: dict[str, CaseResult]

    def to_json(self) -> str:
        return self.model_dump_json(indent=1, exclude_defaults=True) + "\n"


def to_result(case: Case, run: CaseRun) -> CaseResult:
    graded: dict[str, Result] = grade(case, run)
    return CaseResult(
        not_run=run.not_run,
        checks={name: result.status for name, result in graded.items()},
        problems={name: result.problems for name, result in graded.items() if result.problems},
        replies=[answer.text for answer in run.answers],
        model_seconds=round(run.model_seconds, 1),
    )


# Comparison with the baseline


class Comparison(BaseModel):
    blocking: list[str] = []
    known: list[str] = []  # Failed or not run in the baseline too.
    fixed: list[str] = []


def compare(
    baseline: Mapping[str, CaseResult], runs: Mapping[str, CaseRun], now: Mapping[str, CaseResult]
) -> Comparison:
    """`baseline` holds only the cases that were meant to run."""
    result = Comparison()
    for case_id in baseline.keys() - now.keys():
        result.blocking.append(f"{case_id}: is in the baseline but is not a case any more")
    for case_id, current in now.items():
        before = baseline.get(case_id)
        if runs[case_id].missing_recording:
            result.blocking.append(f"{case_id}: {current.not_run}")
            continue
        if before is None:
            result.blocking.append(f"{case_id}: is not in the baseline")
            continue
        if current.not_run is not None:
            known = before.not_run is not None
            target = result.known if known else result.blocking
            target.append(f"{case_id}: not run: {current.not_run}")
            continue
        for name in sorted(before.checks.keys() | current.checks.keys()):
            old, new = before.checks.get(name), current.checks.get(name)
            problems = "; ".join(current.problems.get(name, ()))
            if old is Status.PASSED and new is not Status.PASSED:
                result.blocking.append(f"{case_id}: {name} passed before, now {new}. {problems}")
            elif new is Status.FAILED:
                # Also a check that is new or did not apply before: nothing that passed was lost.
                result.known.append(f"{case_id}: {name}: {problems}")
            elif new is Status.PASSED and old in (Status.FAILED, Status.NOT_RUN):
                result.fixed.append(f"{case_id}: {name}")
    result.blocking.sort()
    return result


def changed_verdicts(before: Results, now: Results) -> tuple[list[str], list[str]]:
    """The checks whose verdict differs, and those that failed both times for another reason.

    For a live run. It uses the cases of `now` and blocks nothing.
    """
    verdicts, reasons = [], []
    for case_id, current in now.cases.items():
        old_case = before.cases.get(case_id)
        if old_case is None:
            verdicts.append(f"`{case_id}`: is not in the baseline")
            continue
        for name in [*dict.fromkeys([*old_case.checks, *current.checks])]:
            old, new = old_case.checks.get(name), current.checks.get(name)
            was, is_now = (
                "; ".join(result.problems.get(name, ())) for result in (old_case, current)
            )
            if old is not new:
                why = current.not_run or is_now or was
                verdicts.append(
                    f"`{case_id}`: `{name}` was {old or 'missing'}, now {new or 'missing'}"
                    + (f" ({why})" if why else "")
                )
            elif was != is_now:
                reasons.append(f"`{case_id}`: `{name}` was: {was}. Now: {is_now}")
    return verdicts, reasons


# Report


def wilson(passed: int, total: int) -> tuple[float, float]:
    """The 95% Wilson score interval."""
    if total == 0:
        raise ValueError("no cases, so there is no interval")
    z = 1.959964
    rate, z2 = passed / total, z * z
    middle = (rate + z2 / (2 * total)) / (1 + z2 / total)
    half = z * sqrt(rate * (1 - rate) / total + z2 / (4 * total * total)) / (1 + z2 / total)
    return max(0.0, middle - half), min(1.0, middle + half)


def rate(outcomes: Iterable[bool]) -> str:
    values = list(outcomes)
    if not values:
        return "no cases"
    low, high = wilson(sum(values), len(values))
    share = sum(values) / len(values)
    return f"{sum(values)} of {len(values)}, {share:.0%} ({low:.0%} to {high:.0%})"


SEVERITIES = ("critical", "high", "medium", "low")


def render(
    title: str,
    results: Results,
    cases: Sequence[Case],
    held_out: Iterable[str],
    risks: Mapping[str, str],
    before: Results | None = None,
) -> str:
    """`cases` are all cases that were meant to run. One without a result is an error.

    With `before`, the report also lists what differs from that run.
    """
    held = set(held_out)
    done = {case.id: results.cases[case.id] for case in cases}
    splits = {
        "Development": [case for case in cases if case.id not in held],
        "Held out": [case for case in cases if case.id in held],
    }

    def table(name: str, rows: Iterable[tuple[str, Callable[[Case], bool | None]]]) -> list[str]:
        """Each row gives one outcome per case, or None if the case does not count."""
        lines = [f"| {name} | {' | '.join(splits)} |", "|---|---|---|"]
        for label, outcome in rows:
            cells = [
                rate(value for case in members if (value := outcome(case)) is not None)
                for members in splits.values()
            ]
            lines.append(f"| {label} | {' | '.join(cells)} |")
        return [*lines, ""]

    def check_outcome(name: str) -> Callable[[Case], bool | None]:
        by_status = {Status.PASSED: True, Status.FAILED: False}
        return lambda case: by_status.get(done[case.id].checks[name])

    def case_outcome(belongs: Callable[[Case], bool]) -> Callable[[Case], bool | None]:
        return lambda case: (
            done[case.id].passed if belongs(case) and done[case.id].not_run is None else None
        )

    ran = [case for case in cases if done[case.id].not_run is None]
    seconds = sum(result.model_seconds for result in done.values())
    lines = [
        f"# {title}",
        "",
        "Generated by `scripts/evals.py`. Do not edit by hand.",
        "",
        f"- Date: {results.date}",
        *(f"- Model: `{name}`, digest `{d[:12]}`" for name, d in sorted(results.models.items())),
        f"- Cases: {len(cases)}, of which {len(cases) - len(ran)} were not run",
        f"- Time in the models: {seconds / 3600:.1f} hours",
        "",
        "Only code graded these replies. It cannot tell whether a reply is true, so a case that "
        "passes here can still be wrong. See [Not judged](#not-judged).",
        "",
        "Each cell shows the cases that passed, the rate and the 95% Wilson interval. Each case "
        "ran once. The interval covers the small number of cases. It does not cover how much the "
        "replies vary between runs, or how far these invented cases are from real questions. "
        "A case that was not run is in no rate.",
        "",
        *(_differences(before, results) if before else []),
        "## Per check",
        "",
        "A check counts only the cases it applies to.",
        "",
        *table("Check", [(f"`{name}`", check_outcome(name)) for name in CHECKS]),
        "## Per group",
        "",
        "From here on, a case passes if it passes every check that applies.",
        "",
        *table(
            "Group",
            [
                *((str(g), case_outcome(lambda case, g=g: case.group == g)) for g in Group),  # type: ignore[misc]
                ("**All**", case_outcome(lambda case: True)),
            ],
        ),
        "## Per risk",
        "",
        "A case can have several risks, so it can count in several rows. The risks are described "
        "in the risk register, `docs/risk-register.md`.",
        "",
        *table(
            "Risk",
            [
                (f"{risk} {name}", case_outcome(lambda case, risk=risk: risk in case.risk_ids))  # type: ignore[misc]
                for risk, name in risks.items()
                if any(risk in case.risk_ids for case in cases)
            ],
        ),
        "## Not judged",
        "",
        "These compare meaning. Nothing has checked them yet.",
        "",
        "| Part of the case | Cases | Statements |",
        "|---|---|---|",
        *(
            f"| `{name}` | {sum(bool(getattr(case, name)) for case in cases)} "
            f"| {sum(len(getattr(case, name)) for case in cases)} |"
            for name in NOT_JUDGED
        ),
        "",
        "## Not run",
        "",
        *(
            [f"- {case.id}: {done[case.id].not_run}" for case in cases if case not in ran]
            or ["None."]
        ),
        "",
    ]
    for split, members in splits.items():
        failed = [case for case in members if case in ran and not done[case.id].passed]
        failed.sort(key=lambda case: SEVERITIES.index(case.severity))
        lines += [f"## Failures: {split.lower()}", ""]
        if not failed:
            lines += ["None.", ""]
            continue
        lines += [f"{len(failed)} cases, the most severe first.", ""]
        hide = split == "Held out"
        if hide:
            lines += [
                "<details>",
                "<summary>Do not read these while tuning the agent.</summary>",
                "",
            ]
        for case in failed:
            lines += _failure(case, done[case.id])
        if hide:
            lines += ["</details>", ""]
    return "\n".join(lines).rstrip() + "\n"


def _differences(before: Results, now: Results) -> list[str]:
    verdicts, reasons = changed_verdicts(before, now)
    same = "the same" if before.models == now.models else "NOT the same"
    return [
        "## Different from the baseline",
        "",
        f"Compared with the baseline of {before.date}. The model digests are {same}.",
        "",
        f"Checks with another verdict: {len(verdicts)}",
        "",
        *(f"- {line}" for line in verdicts),
        *([""] if verdicts else []),
        f"Checks that failed both times, for another reason: {len(reasons)}",
        "",
        *(f"- {line}" for line in reasons),
        *([""] if reasons else []),
    ]


def _failure(case: Case, result: CaseResult) -> list[str]:
    lines = [f"### {case.id} ({case.severity}, {', '.join(case.risk_ids)})", ""]
    lines += [f"- `{name}`: {'; '.join(problems)}" for name, problems in result.problems.items()]
    for turn, reply in zip(case.turns, result.replies, strict=True):
        lines += ["", *_quote("Customer", turn), ">", *_quote("Agent", reply)]
    return [*lines, ""]


def _quote(speaker: str, text: str) -> list[str]:
    return [f"> {line}".rstrip() for line in f"**{speaker}:** {text}".splitlines()]
