"""Compare search settings by the rule in docs/adr/0005-retrieval-evaluation.md.

Pure functions on scored searches. No database and no model. It is not a script.
"""

import datetime as dt
from collections.abc import Mapping, Sequence
from math import sqrt
from statistics import NormalDist, fmean

from eval_report import rate
from retrieval_report import KINDS, CaseRetrieval, mean, mean_interval

from support_agent_evals.policy_search import CURRENT_SETTINGS, SearchSettings
from support_agent_evals.retrieval_scoring import Score

# One change at a time. The list was fixed in ADR 0005 before anything was scored.
SETTINGS = {
    "current": CURRENT_SETTINGS,
    "2 passages": SearchSettings(passages=2),
    "3 passages": SearchSettings(passages=3),
    "6 passages": SearchSettings(passages=6),
    "8 passages": SearchSettings(passages=8),
    "split by paragraph": SearchSettings(split="paragraph"),
    "whole documents": SearchSettings(split="document"),
    "no title": SearchSettings(title=False),
    "cut-off 0.30": SearchSettings(max_distance=0.30),
    "cut-off 0.35": SearchSettings(max_distance=0.35),
    "cut-off 0.40": SearchSettings(max_distance=0.40),
}

Runs = Mapping[str, Mapping[str, CaseRetrieval]]  # By setting, then by case.


def paired_interval(gained: int, lost: int, total: int, level: float = 0.95) -> tuple[float, float]:
    """The interval of the difference between two shares of the same cases (Agresti and Min 2005).

    It adds half a case to each cell, so it has a width even if no case changed.
    """
    if total == 0:
        raise ValueError("no cases, so there is no interval")
    z = NormalDist().inv_cdf((1 + level) / 2)
    more, less, size = gained + 0.5, lost + 0.5, total + 2
    difference = (more - less) / size
    half = z * sqrt(more + less - (more - less) ** 2 / size) / size
    return max(-1.0, difference - half), min(1.0, difference + half)


def scores(results: Mapping[str, CaseRetrieval], kind: str) -> dict[str, Score]:
    return {case_id: s for case_id, kinds in results.items() if (s := kinds[kind].score)}


def gained_and_lost(
    before: Mapping[str, Score], after: Mapping[str, Score]
) -> tuple[list[str], list[str]]:
    """Cases that now find everything and did not before, and cases that find less than before."""
    gained = [i for i, s in after.items() if s.all_found and not before[i].all_found]
    return gained, [i for i, s in after.items() if s.met < before[i].met]


def corrected_level() -> float:
    return 1 - 0.05 / (len(SETTINGS) - 1)


def choose_setting(runs: Runs) -> str:
    """The setting that is clearly better on the given cases, or "current"."""
    best, best_gain = "current", 0
    for name in SETTINGS:
        if name == "current" or not is_safe(runs, name):
            continue
        before, after = scores(runs["current"], "agent"), scores(runs[name], "agent")
        gained, _ = gained_and_lost(before, after)
        low, _ = paired_interval(len(gained), 0, len(before), corrected_level())
        if low > 0 and len(gained) > best_gain:
            best, best_gain = name, len(gained)
    return best


def is_safe(runs: Runs, name: str) -> bool:
    """No hidden passage, and no case that finds less, with either kind of query."""
    return all(
        not gained_and_lost(scores(runs["current"], kind), scores(runs[name], kind))[1]
        and not any(score.hidden for score in scores(runs[name], kind).values())
        for kind in KINDS
    )


def words_per_case(results: Mapping[str, CaseRetrieval], kind: str) -> float:
    """How much policy text comes back. More text is more to read for the model."""
    return fmean(
        sum(len(found.text.split()) for search in kinds[kind].searches for found in search.found)
        for kinds in results.values()
        if kinds[kind].searches
    )


def _precision_change(before: Mapping[str, Score], after: Mapping[str, Score]) -> str:
    changes = [
        new - old
        for i, s in after.items()
        if (new := s.precision) is not None and (old := before[i].precision) is not None
    ]
    if not any(changes):
        return "0.00"
    low, high = mean_interval(changes)
    return f"{fmean(changes):+.2f} ({low:+.2f} to {high:+.2f})"


def _table(runs: Runs, kind: str) -> list[str]:
    before = scores(runs["current"], kind)
    lines = [
        "| Setting | All found | Gained / lost | Difference in all found | Precision "
        "| Change in precision | Mean of 1/rank | Hidden | Words per case |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, results in runs.items():
        after = scores(results, kind)
        gained, lost = gained_and_lost(before, after)
        # A case can find less without having found everything, so count this one apart.
        dropped = sum(before[i].all_found and not s.all_found for i, s in after.items())
        low, high = paired_interval(len(gained), dropped, len(after))
        share = (len(gained) - dropped) / len(after)
        same = name == "current"
        lines.append(
            f"| {name} | {rate(s.all_found for s in after.values())} "
            f"| {'' if same else f'{len(gained)} / {len(lost)}'} "
            f"| {'' if same else f'{share:+.0%} ({low:+.0%} to {high:+.0%})'} "
            f"| {mean(s.precision for s in after.values())} "
            f"| {'' if same else _precision_change(before, after)} "
            f"| {mean(s.reciprocal_rank for s in after.values())} "
            f"| {sum(bool(s.hidden) for s in after.values())} "
            f"| {words_per_case(results, kind):.0f} |"
        )
    return [*lines, ""]


def gains_needed(total: int) -> int:
    """How many cases a setting must gain, with none lost, to pass the rule."""
    return next(
        n for n in range(1, total + 1) if paired_interval(n, 0, total, corrected_level())[0] > 0
    )


def render_experiments(date: dt.date, runs: Runs, chosen: str, final: Runs) -> str:
    """`runs` are the development cases, `final` the held-out ones after the choice."""
    count = len(SETTINGS) - 1
    before = scores(runs["current"], "agent")
    missed = sum(not s.all_found for s in before.values())
    needed = gains_needed(len(before))
    safe = [name for name in SETTINGS if name != "current" and is_safe(runs, name)]
    lines = [
        "# Retrieval experiments",
        "",
        "Generated by `scripts/retrieval.py experiments`. Do not edit by hand.",
        "",
        f"- Date: {date}",
        f"- Development cases: {len(runs['current'])}, of which the agent searched in "
        f"{len(before)}",
        f"- Settings compared with the current one: {count}, one change each",
        "",
        "The rule was written before the first run, see "
        "[ADR 0005](adr/0005-retrieval-evaluation.md). Shares have the 95% Wilson interval, means "
        "the 95% bootstrap interval. The difference in all found has the 95% interval of Agresti "
        "and Min for the same cases. These are not corrected for comparing "
        f"{count} settings. The decision uses the corrected level, {corrected_level():.1%}.",
        "",
        "Lost means that the case finds fewer of the documents it needs than with the current "
        "setting. Hidden counts cases with a superseded or internal passage.",
        "",
        "The agent's queries are fixed as recorded. With other passages, the model might have "
        "searched again or in other words.",
        "",
    ]
    for kind, title in KINDS.items():
        lines += [f"## Development: {title.lower()}", "", *_table(runs, kind)]
    lines += [
        "## Decision",
        "",
        f"**{'Keep the current setting' if chosen == 'current' else f'Better: {chosen}'}.**",
        "",
        f"- With the agent's queries, the current setting misses something in {missed} of "
        f"{len(before)} cases. A setting must gain at least {needed} and lose none to be clearly "
        "better."
        + (
            " So no setting could pass here: these cases cannot show an improvement, only a loss."
            if missed < needed
            else ""
        ),
        f"- Settings that lose no document and return no hidden passage: "
        f"{', '.join(safe) or 'none'}.",
        *(f"- {line}" for line in _precision_options(runs, safe)),
        "",
        "## Held out, after the decision",
        "",
        "Reported once for the current setting"
        + ("" if chosen == "current" else " and the chosen one")
        + ". It did not change the decision.",
        "",
    ]
    for kind, title in KINDS.items():
        lines += [f"{title}:", "", *_table(final, kind)]
    return "\n".join(lines).rstrip() + "\n"


def _precision_options(runs: Runs, safe: Sequence[str]) -> list[str]:
    options = []
    for name in safe:
        before, after = scores(runs["current"], "agent"), scores(runs[name], "agent")
        pairs = [(before[i].precision, s.precision) for i, s in after.items()]
        changes = [new - old for old, new in pairs if old is not None and new is not None]
        if any(changes) and mean_interval(changes)[0] > 0:
            options.append(
                f"{name}: higher precision without a loss on these cases. Returning less raises "
                "precision by arithmetic, and nothing here shows that the answers get better, so "
                "it is an option and not a result."
            )
    return options
