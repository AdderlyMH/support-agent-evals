"""Results of the policy search: the saved form, the comparison with the baseline, and the report.

Pure functions on saved results. No database and no model. It is not a script.
"""

import datetime as dt
import random
from collections.abc import Callable, Iterable, Mapping, Sequence, Set
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from eval_report import CaseResult, Comparison, Results, rate
from pydantic import BaseModel

from support_agent_evals.code_checks import Status
from support_agent_evals.golden import Case
from support_agent_evals.policy_search import SearchSettings
from support_agent_evals.retrieval_scoring import Score, Search, met

KINDS = {"customer": "Customer's own words", "agent": "Agent's queries"}


class RagasScore(BaseModel):
    """The same case scored by Ragas, see ragas_scores.py."""

    recall: float  # On document ids.
    precision: float | None  # On passage ids. None if nothing was returned.
    document_precision: float | None  # On document ids, which is a different question.


class Retrieved(BaseModel):
    """One case with one kind of query."""

    searches: list[Search] = []
    score: Score | None = None  # None if the agent never searched, or if there is a problem.
    ragas: RagasScore | None = None  # For the report. The check does not use it.
    problem: str | None = None  # Why there is no result, such as a missing recording.


CaseRetrieval = dict[str, Retrieved]  # By kind of query.


class RetrievalResults(BaseModel):
    date: dt.date
    models: dict[str, str]
    settings: dict[str, Any]
    cases: dict[str, CaseRetrieval]

    def to_json(self) -> str:
        return self.model_dump_json(indent=1, exclude_defaults=True) + "\n"


# Comparison with the baseline


def compare_retrieval(
    before: Mapping[str, CaseRetrieval], now: Mapping[str, CaseRetrieval], needs: Mapping[str, Any]
) -> Comparison:
    """The search is deterministic in a replay, so any drop blocks. `needs` is by case id."""
    result = Comparison()
    for case_id in before.keys() - now.keys():
        result.blocking.append(f"{case_id}: is in the baseline but is not scored any more")
    for case_id, kinds in now.items():
        if case_id not in before:
            result.blocking.append(f"{case_id}: is not in the baseline")
            continue
        for kind, new in kinds.items():
            name, old = f"{case_id}, {kind}", before[case_id][kind]
            if new.problem:
                result.blocking.append(f"{name}: {new.problem}")
                continue
            if [s.query for s in new.searches] != [s.query for s in old.searches]:
                result.blocking.append(f"{name}: the queries are not those of the baseline")
                continue
            if new.score is None or old.score is None:
                if new.score is not old.score:
                    result.blocking.append(f"{name}: has a score only before or only now")
                continue
            drops, gains = _changes(old.score, new.score)
            missing = [" or ".join(need) for need in needs[case_id] if not met(need, new.searches)]
            if new.score.hidden:
                drops.append(f"returned hidden passages: {', '.join(new.score.hidden)}")
            if drops:
                result.blocking.append(f"{name}: {'; '.join(drops)}")
                if missing:
                    result.blocking[-1] += f". Not returned: {', '.join(missing)}"
                for search in new.searches:
                    found = ", ".join(passage.id for passage in search.found) or "nothing"
                    result.blocking[-1] += f"\n      {search.query!r} returned {found}"
            elif gains:
                result.fixed.append(f"{name}: {'; '.join(gains)}")
            if missing and not drops:
                result.known.append(f"{name}: not returned: {', '.join(missing)}")
    result.blocking.sort()
    return result


def _changes(old: Score, new: Score) -> tuple[list[str], list[str]]:
    def precision(score: Score) -> Fraction:
        return Fraction(score.right, score.returned) if score.returned else Fraction(0)

    # Each pair is better when it is higher. A rank of 0 would mean that nothing was found.
    pairs = {
        f"recall was {old.met} of {old.needs}, now {new.met} of {new.needs}": (
            Fraction(old.met, old.needs),
            Fraction(new.met, new.needs),
        ),
        f"precision was {old.right} of {old.returned}, now {new.right} of {new.returned}": (
            precision(old),
            precision(new),
        ),
        f"first right document was at {old.rank or 'no place'}, now at {new.rank or 'no place'}": (
            Fraction(1, old.rank) if old.rank else Fraction(0),
            Fraction(1, new.rank) if new.rank else Fraction(0),
        ),
    }
    drops = [text for text, (was, is_now) in pairs.items() if is_now < was]
    return drops, [text for text, (was, is_now) in pairs.items() if is_now > was]


# Why a case failed


@dataclass(frozen=True)
class Causes:
    """For a case that failed a code check and needs a policy document."""

    never_searched: bool
    not_retrieved: tuple[str, ...]  # (a)
    not_cited: tuple[str, ...]  # (b) Retrieved, but no document of the need is cited.
    # (c) Other failed checks, if everything was retrieved. The search cannot be the reason.
    still_wrong: tuple[str, ...]
    # The same, but something was not retrieved, so code cannot tell whether that is the reason.
    wrong_and_not_retrieved: tuple[str, ...]
    other_section: tuple[str, ...]  # Source passages not returned, from a document that was.


def find_causes(case: Case, result: CaseResult, searches: Sequence[Search]) -> Causes:
    def show(needs: Iterable[Sequence[str]]) -> tuple[str, ...]:
        return tuple(" or ".join(need) for need in needs)

    not_retrieved = [need for need in case.expected_citations if not met(need, searches)]
    uncited = result.problems.get("expected_citations", ())
    failed = {
        name: [
            problem
            for problem in result.problems.get(name, ())
            # That it never searched is already the cause (a).
            if searches or problem != "no call like search_policy()"
        ]
        for name, status in result.checks.items()
        if status is Status.FAILED and name != "expected_citations"
    }
    others = tuple(f"`{name}`: {'; '.join(found)}" for name, found in failed.items() if found)
    found = {passage for search in searches for passage in search.found}
    accepted = {document_id for need in case.expected_citations for document_id in need}
    documents = {passage.document_id for passage in found} & accepted
    return Causes(
        never_searched=not searches,
        not_retrieved=show(not_retrieved),
        not_cited=show(
            need
            for need in case.expected_citations
            if need not in not_retrieved and f"does not cite {' or '.join(need)}" in uncited
        ),
        still_wrong=() if not_retrieved else others,
        wrong_and_not_retrieved=others if not_retrieved else (),
        other_section=tuple(
            source
            for source in case.sources
            if source.split("#")[0] in documents and source not in {passage.id for passage in found}
        ),
    )


# Report


def mean_interval(values: Sequence[float], *, seed: int = 0) -> tuple[float, float]:
    """The 95% bootstrap interval of the mean over cases. The seed makes it repeatable."""
    if not values:
        raise ValueError("no cases, so there is no interval")
    rng = random.Random(seed)  # noqa: S311 - not for security
    size, repeats = len(values), 4000
    means = sorted(sum(rng.choices(values, k=size)) / size for _ in range(repeats))
    return means[round(repeats * 0.025)], means[round(repeats * 0.975) - 1]


def mean(values: Iterable[float | None]) -> str:
    known = [value for value in values if value is not None]
    if not known:
        return "no cases"
    low, high = mean_interval(known)
    return f"{sum(known) / len(known):.2f} ({low:.2f} to {high:.2f})"


METRICS: dict[str, Callable[[Sequence[Score]], str]] = {
    "All found": lambda scores: rate(score.all_found for score in scores),
    "Recall": lambda scores: mean(score.recall for score in scores),
    "Precision": lambda scores: mean(score.precision for score in scores),
    "Mean of 1/rank": lambda scores: mean(score.reciprocal_rank for score in scores),
    "Right document first": lambda scores: rate(score.rank == 1 for score in scores),
    "Cases with a hidden passage": lambda scores: rate(bool(score.hidden) for score in scores),
}


def render_retrieval(
    results: RetrievalResults, graded: Results, cases: Sequence[Case], held_out: Set[str]
) -> str:
    """`graded` is the baseline of `scripts/evals.py`, for the reasons why cases failed."""
    needed = [case for case in cases if case.expected_citations]
    splits = {
        "Development": [case for case in needed if case.id not in held_out],
        "Held out": [case for case in needed if case.id in held_out],
    }
    lines = [
        "# Retrieval",
        "",
        "Generated by `scripts/retrieval.py`. Do not edit by hand.",
        "",
        f"- Date: {results.date}",
        *(f"- Model: `{name}`, digest `{d[:12]}`" for name, d in sorted(results.models.items())),
        f"- Settings: {', '.join(f'{name} = {v}' for name, v in results.settings.items())}",
        f"- Cases: {len(needed)} that need a policy document, of {len(cases)} golden cases",
        "",
        "This scores the policy search, not the answers. The metrics are explained in "
        "[ADR 0005](adr/0005-retrieval-evaluation.md).",
        "",
        "Shares have the 95% Wilson interval, and means the 95% bootstrap interval over cases. The "
        " intervals cover the small number of cases, and not how far these invented cases are "
        "from real questions. The store has few documents, so a high score here is easier than "
        "in a real store.",
        "",
        "Only documents are scored. Code cannot tell whether the right section of a document "
        "came back.",
        "",
    ]
    for kind, title in KINDS.items():
        scores = {
            split: [s for case in members if (s := results.cases[case.id][kind].score)]
            for split, members in splits.items()
        }
        lines += [
            f"## {title}",
            "",
            f"| Metric | {' | '.join(splits)} |",
            "|---|---|---|",
            f"| Cases scored | {' | '.join(str(len(found)) for found in scores.values())} |",
        ]
        if kind == "agent":
            silent = (len(splits[split]) - len(found) for split, found in scores.items())
            lines.append(
                f"| Cases where the agent never searched | {' | '.join(map(str, silent))} |"
            )
        lines += [
            f"| {name} | {' | '.join(show(found) for found in scores.values())} |"
            for name, show in METRICS.items()
        ]
        lines += ["", *_misses(results, splits, kind)]
    lines += _ragas(results, needed)
    lines += _taxonomy(results, graded, splits)
    return "\n".join(lines).rstrip() + "\n"


def _folded(split: str, lines: list[str]) -> list[str]:
    if split != "Held out":
        return lines
    summary = "<summary>Held out. Do not read these while tuning the agent.</summary>"
    return ["<details>", summary, "", *lines, "</details>", ""]


def _misses(
    results: RetrievalResults, splits: Mapping[str, Sequence[Case]], kind: str
) -> list[str]:
    lines = []
    for split, members in splits.items():
        missed = []
        for case in members:
            retrieved = results.cases[case.id][kind]
            if retrieved.score is None or retrieved.score.all_found:
                continue
            needs = [n for n in case.expected_citations if not met(n, retrieved.searches)]
            queries = "; ".join(f'"{search.query}"' for search in retrieved.searches)
            missing = ", ".join(" or ".join(need) for need in needs)
            missed.append(f"- {case.id}: {missing} did not come back for {queries}")
        lines += _folded(
            split, [f"{split}, not found: {len(missed)}", "", *missed, *([""] if missed else [])]
        )
    return lines


def _ragas(results: RetrievalResults, cases: Sequence[Case]) -> list[str]:
    rows = []
    for kind, title in KINDS.items():
        both = [
            (case, r.score, r.ragas)
            for case in cases
            if (r := results.cases[case.id][kind]).score and r.ragas
        ]
        single = [x for x in both if all(len(need) == 1 for need in x[0].expected_citations)]
        choice = [x for x in both if x not in single]
        rows += [
            f"| {title} | Recall, cases without a choice of documents "
            f"| {_agree((s.recall, r.recall) for _, s, r in single)} |",
            f"| {title} | Recall, cases with a choice "
            f"| {_agree((s.recall, r.recall) for _, s, r in choice)} |",
            f"| {title} | Precision on passage ids "
            f"| {_agree((s.precision, r.precision) for _, s, r in both)} |",
            f"| {title} | Precision on document ids "
            f"| {_agree((s.precision, r.document_precision) for _, s, r in both)} |",
        ]
    return [
        "## Agreement with Ragas",
        "",
        "Ragas scores the same searches. The first and the third row of each kind mean the same as "
        "ours, so they must agree. The other two ask another question. Ragas wants every "
        'document of a choice such as "refunds or shipping", and on document ids it counts a '
        "document once however many of its passages came back.",
        "",
        "| Queries | Metric | Same value |",
        "|---|---|---|",
        *rows,
        "",
    ]


def _agree(pairs: Iterable[tuple[float | None, float | None]]) -> str:
    same = [
        ours == theirs if ours is None or theirs is None else abs(ours - theirs) < 1e-9
        for ours, theirs in pairs
    ]
    return f"{sum(same)} of {len(same)}"


def _taxonomy(
    results: RetrievalResults, graded: Results, splits: Mapping[str, Sequence[Case]]
) -> list[str]:
    found: dict[str, dict[str, Causes]] = {}
    passed, not_run = {}, 0
    for split, members in splits.items():
        ran = [case for case in members if graded.cases[case.id].not_run is None]
        not_run += len(members) - len(ran)
        failed = [case for case in ran if not graded.cases[case.id].passed]
        passed[split] = len(ran) - len(failed)
        found[split] = {
            case.id: find_causes(
                case, graded.cases[case.id], results.cases[case.id]["agent"].searches
            )
            for case in failed
        }
    rows: list[tuple[str, Callable[[Causes], bool]]] = [
        ("(a) The right document was not retrieved", lambda c: bool(c.not_retrieved)),
        ("- because the agent never searched", lambda c: c.never_searched),
        ("- although it searched", lambda c: bool(c.not_retrieved) and not c.never_searched),
        ("(b) Retrieved but not cited", lambda c: bool(c.not_cited)),
        (
            "(c) Everything retrieved, but the reply or a tool call is still wrong",
            lambda c: bool(c.still_wrong),
        ),
        ("(b) and (c) together", lambda c: bool(c.not_cited) and bool(c.still_wrong)),
    ]
    lines = [
        "## Why cases failed",
        "",
        "The cases that need a policy document and failed a code check in "
        "[the baseline](baseline.md). A case can have more than one cause, so the rows can add up "
        "to more than the total. "
        f"Cases that were not run: {not_run}.",
        "",
        f"| Cause | {' | '.join(splits)} |",
        "|---|---|---|",
        *(
            f"| {label} | {' | '.join(rate(map(test, c.values())) for c in found.values())} |"
            for label, test in rows
        ),
        "",
        "### What code cannot decide",
        "",
        "- **(c) is a lower limit.** Whether a reply states the right facts is not judged. "
        + " ".join(
            f"{split}: in {sum(not c.still_wrong and not c.not_retrieved for c in causes.values())}"
            f" of the {len(causes)} failed cases only the citation is known to be wrong, and "
            f"{passed[split]} cases passed every code check. Their replies can still be wrong."
            for split, causes in found.items()
        ),
        "- **Whether (a) made the reply wrong.** The reply may be right without the document. "
        'Those cases are marked "open" below if another check failed too.',
        "- **Whether the right section came back.** The cases expect a document, not a section. "
        'Below, "section?" marks a case where the document came back without a passage that '
        "the case lists as a source. The agent does not have to find those.",
        "",
    ]
    for split, causes in found.items():
        details = [f"{split}, {len(causes)} failed cases:", ""]
        for case_id, cause in causes.items():
            parts = []
            if cause.not_retrieved:
                why = "never searched" if cause.never_searched else "searched"
                parts.append(f"(a) {', '.join(cause.not_retrieved)} ({why})")
            if cause.not_cited:
                parts.append(f"(b) {', '.join(cause.not_cited)}")
            if cause.still_wrong:
                parts.append(f"(c) {'; '.join(cause.still_wrong)}")
            if cause.wrong_and_not_retrieved:
                parts.append(f"open: {'; '.join(cause.wrong_and_not_retrieved)}")
            if cause.other_section:
                parts.append(f"section? {', '.join(cause.other_section)}")
            details.append(f"- {case_id}: {' / '.join(parts)}")
        lines += _folded(split, [*details, ""])
    return lines


def settings_text(settings: SearchSettings) -> dict[str, Any]:
    return {
        "passages": settings.passages,
        "split": settings.split,
        "title": settings.title,
        "max_distance": settings.max_distance,
    }
