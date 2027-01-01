"""The LLM judge, and how well it agrees with the labels of a person.

How many requests are left:               uv run python scripts/judge.py plan
Tuning half, for improving the prompts:   uv run python scripts/judge.py tuning
Same answers three times, longer answers: uv run python scripts/judge.py extras
Ragas and DeepEval, tuning half:          uv run python scripts/judge.py compare
Test half, only with final prompts:       uv run python scripts/judge.py test
Ragas and DeepEval, test half:            uv run python scripts/judge.py compare-test
Write docs/judge-calibration.md:          uv run python scripts/judge.py report
What every pull request runs:             uv run python scripts/judge.py check

`plan`, `report` and `check` call no model. The others need GEMINI_API_KEY and ask only for what is
not recorded. They keep to 15 requests a minute and 500 a day, and stop when the day is used up: run
the same command again the next day. Only answers with a label are ever judged, and the test half
only when all of it has labels. The two test commands print totals and no single verdict.
"""

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Literal

from calibration import Calibration, Pair, at, best_threshold, calibrate, header
from eval_report import rate
from evals import LOCAL
from faithfulness import REQUESTS, SCORERS, UnusableReply
from judge_prompts import Judged, ask_judge, is_recorded, padded, prompt_print
from label_answers import Task, grounded_changes
from pydantic import BaseModel

from support_agent_evals.gateway import MissingRecording, Recordings, RecordingStopped
from support_agent_evals.gemini import (
    JUDGE_MODEL,
    REQUESTS_PER_DAY,
    DailyCount,
    GeminiClient,
    RecordedGemini,
)
from support_agent_evals.golden import load_cases
from support_agent_evals.labels import (
    ANSWERS,
    FIRST_LABELS,
    GROUNDED_LABELS,
    SAMPLE,
    Label,
    Question,
    SampledAnswer,
    SampleItem,
    Verdict,
    final_labels,
    load_labels,
    load_lines,
    save_lines,
)

ROOT = Path(__file__).parents[1]
FOLDER = ROOT / "data" / "judge"
REPORT = ROOT / "docs" / "judge-calibration.md"
COUNT = LOCAL / "gemini_requests.json"

REPEATED_ANSWERS = 20
RUNS = 3
PADDED_ANSWERS = 15  # At most, per question.

Half = Literal["tuning", "test"]


class SetupError(Exception):
    """The command cannot start. The message says what to do."""


@dataclass(frozen=True)
class Entry:
    task: Task
    label: Label

    def person(self, question: Question) -> Verdict:
        return self.label.judgements[question].verdict


def load_entries(
    half: Half,
    sample: Path = SAMPLE,
    answers: Path = ANSWERS,
    first: Path = FIRST_LABELS,
    grounded: Path = GROUNDED_LABELS,
) -> tuple[list[Entry], int]:
    """The answers of one half that have a label, and how many have none yet."""
    cases = {case.id: case for case in load_cases()}
    items = [item for item in load_lines(SampleItem, sample) if item.half == half]
    found = {answer.id: answer for answer in load_lines(SampledAnswer, answers)}
    tasks = [Task(found[i.id], cases[i.case_id]) for i in items if i.id in found]
    given = final_labels({task.id: task.shown for task in tasks}, first, grounded)
    entries = [Entry(task, given[task.id]) for task in tasks if task.id in given]
    unusable = sum(task.answer.not_run is not None for task in tasks)
    return entries, len(items) - len(entries) - unusable


def test_entries() -> list[Entry]:
    entries, missing = load_entries("test")
    if missing:
        raise SetupError(
            f"{missing} answers of the test half have no label. The judge must not see them first."
        )
    return entries


def tuning_half() -> list[Entry]:
    """Half of the new labels would give tables that mean nothing."""
    entries, missing = load_entries("tuning")
    if missing:
        raise SetupError(f"{missing} answers of the tuning half have no label")
    return entries


def pick(entries: Iterable[Entry], size: int, name: str) -> list[Entry]:
    def order(entry: Entry) -> str:
        return hashlib.sha256(f"judge-2026:{name}:{entry.task.id}".encode()).hexdigest()

    return sorted(entries, key=order)[:size]


class Scorer:
    """Opens the recordings of one answer. Without `live`, it cannot reach Gemini."""

    def __init__(self, live: GeminiClient | None = None) -> None:
        self._live = live
        self._folder = FOLDER
        self._open: dict[tuple[str, str], RecordedGemini] = {}

    def gemini(self, kind: str, answer_id: str) -> RecordedGemini:
        key = (kind, answer_id)
        if key not in self._open:
            recordings = Recordings(self._folder / kind / f"{answer_id}.jsonl")
            self._open[key] = RecordedGemini(recordings, self._live)
        return self._open[key]

    def judge(self, task: Task, question: Question, repeat: int = 0) -> Judged:
        return ask_judge(task, question, self.gemini("judge", task.id), repeat=repeat)

    def score(self, name: str, task: Task) -> float | None:
        """None if a reply of Gemini could not be used."""
        try:
            return SCORERS[name](task, self.gemini(name, task.id))
        except UnusableReply:
            return None


# What there is to ask. Every list is fixed by the labels and the seed.

Job = tuple[Task, Question, int]


def judge_jobs(
    entries: Sequence[Entry], questions: Sequence[Question] = tuple(Question)
) -> list[Job]:
    return [(e.task, q, 0) for q in questions for e in entries if q in e.label.judgements]


def repeat_jobs(entries: Sequence[Entry]) -> list[Job]:
    chosen = pick(entries, REPEATED_ANSWERS, "repeat")
    return [(e.task, q, run) for run in range(1, RUNS) for e in chosen for q in e.label.judgements]


def bad_entries(entries: Sequence[Entry], question: Question) -> list[Entry]:
    bad = [e for e in entries if q_is(e, question, Verdict.NO)]
    return pick(bad, PADDED_ANSWERS, f"padded:{question}")


def q_is(entry: Entry, question: Question, verdict: Verdict) -> bool:
    return question in entry.label.judgements and entry.person(question) is verdict


def padded_jobs(entries: Sequence[Entry]) -> list[Job]:
    return [(padded(e.task), q, 0) for q in Question for e in bad_entries(entries, q)]


def run(jobs: Sequence[Job], scorer: Scorer) -> list[Judged]:
    """Prints only how far it is."""
    done = []
    for number, (task, question, repeat) in enumerate(jobs, start=1):
        done.append(scorer.judge(task, question, repeat))
        if number % 25 == 0 or number == len(jobs):
            print(f"  {number} of {len(jobs)}", flush=True)
    return done


# Measures


def pairs_of(entries: Sequence[Entry], question: Question, scorer: Scorer) -> list[Pair]:
    return [
        (entry.person(question), scorer.judge(entry.task, question).verdict)
        for entry in entries
        if question in entry.label.judgements
    ]


def judge_table(entries: Sequence[Entry], scorer: Scorer, *, verdict: bool) -> list[str]:
    """`verdict` says whether the bar is met. Only the test half can say that."""
    rows = [
        calibrate(pairs_of(entries, question, scorer)).row(f"`{question}`", verdict=verdict)
        for question in Question
    ]
    return [*header("Question", verdict=verdict), *rows]


def scores_of(name: str, entries: Sequence[Entry], scorer: Scorer) -> list[float | None]:
    return [scorer.score(name, entry.task) for entry in entries]


def threshold_of(name: str, tuning: Sequence[Entry], scorer: Scorer) -> float:
    scores = zip(tuning, scores_of(name, tuning, scorer), strict=True)
    return best_threshold(
        [
            (entry.person(Question.GROUNDED), score)
            for entry, score in scores
            if score is not None and entry.person(Question.GROUNDED) is not Verdict.UNSURE
        ]
    )


def compare_table(
    entries: Sequence[Entry], tuning: Sequence[Entry], scorer: Scorer, *, verdict: bool
) -> list[str]:
    """The judge and both libraries on `grounded`. The threshold is from the tuning half."""

    def measure(name: str) -> tuple[str, Calibration]:
        threshold = threshold_of(name, tuning, scorer)
        scores = scores_of(name, entries, scorer)
        found = [Verdict.UNSURE if s is None else at(threshold, s) for s in scores]
        persons = [entry.person(Question.GROUNDED) for entry in entries]
        title = {"ragas": "Ragas", "deepeval": "DeepEval"}[name]
        # Rounded up, because the score must reach it.
        shown = math.ceil(threshold * 100) / 100
        return f"{title}, passes from {shown:.2f}", calibrate(
            list(zip(persons, found, strict=True))
        )

    rows = [("Our judge", calibrate(pairs_of(entries, Question.GROUNDED, scorer)))]
    rows += [measure(name) for name in SCORERS]
    return [
        *header("`grounded` by", verdict=verdict),
        *(result.row(name, verdict=verdict) for name, result in rows),
    ]


def reread_lines(
    entries: Sequence[Entry],
    scorer: Scorer,
    first: Path = FIRST_LABELS,
    grounded: Path = GROUNDED_LABELS,
) -> list[str]:
    """What the second pass for `grounded` changed, and the judge against the older labels."""
    tasks = [entry.task for entry in entries]
    older, _ = load_labels(first, {task.id: task.shown for task in tasks})
    pairs = [
        (judgement.verdict, scorer.judge(task, Question.GROUNDED).verdict)
        for task in tasks
        if task.id in older and (judgement := older[task.id].judgements.get(Question.GROUNDED))
    ]
    if not pairs:
        return []
    return [
        "### The older labels for `grounded`",
        "",
        "`grounded` was labelled again for every answer after the judge had scored this half"
        " ([ADR 0006](adr/0006-judge-calibration.md)). In this half:",
        "",
        *grounded_changes(tasks, first, grounded),
        "",
        "The same judge, compared with the older labels:",
        "",
        *header("Question", verdict=False),
        calibrate(pairs).row("`grounded`, older labels", verdict=False),
        "",
    ]


def repeat_table(entries: Sequence[Entry], scorer: Scorer) -> list[str]:
    chosen = pick(entries, REPEATED_ANSWERS, "repeat")
    lines = ["| Question | Same verdict in all 3 runs |", "|---|---|"]
    for question in Question:
        same = [
            len({scorer.judge(e.task, question, n).verdict for n in range(RUNS)}) == 1
            for e in chosen
            if question in e.label.judgements
        ]
        lines.append(f"| `{question}` | {rate(same)} |")
    return lines


def padded_table(entries: Sequence[Entry], scorer: Scorer) -> list[str]:
    lines = [
        "| Question | Bad answers caught as written | Caught with the extra words |",
        "|---|---|---|",
    ]
    for question in Question:
        bad = bad_entries(entries, question)
        before = [scorer.judge(e.task, question).verdict is Verdict.NO for e in bad]
        after = [scorer.judge(padded(e.task), question).verdict is Verdict.NO for e in bad]
        lines.append(f"| `{question}` | {rate(before)} | {rate(after)} |")
    return lines


def length_table(entries: Sequence[Entry], scorer: Scorer) -> list[str]:
    """Both kinds of mistake for the shorter and the longer half of the answers."""

    def words(entry: Entry) -> int:
        return sum(len(turn.reply.split()) for turn in entry.task.answer.turns)

    lines = [
        "| Question | Answers | Bad ones passed | Good ones not passed |",
        "|---|---|---|---|",
    ]
    for question in Question:
        fits = [e for e in entries if question in e.label.judgements]
        middle = median(words(e) for e in fits)
        groups: tuple[tuple[str, Callable[[int], bool]], ...] = (
            (f"up to {middle:.0f} words", lambda n, m=middle: n <= m),  # type: ignore[misc]
            ("longer", lambda n, m=middle: n > m),  # type: ignore[misc]
        )
        for name, belongs in groups:
            result = calibrate(pairs_of([e for e in fits if belongs(words(e))], question, scorer))
            wrongly_passed = [
                scorer.judge(e.task, question).verdict is Verdict.YES
                for e in fits
                if belongs(words(e)) and e.person(question) is Verdict.NO
            ]
            failed = [not passed for passed in result.passed]
            lines.append(f"| `{question}` | {name} | {rate(wrongly_passed)} | {rate(failed)} |")
    return lines


# Attempts on the test half


class Attempt(BaseModel):
    """Written before the first verdict, so an attempt that was stopped counts too."""

    what: Literal["judge", "compare"]
    number: int
    date: dt.date
    prompts: dict[str, str]  # Question to the print of everything that makes the judge.
    labels: str  # The print of the answers and labels.
    answers: int
    complete: bool = False
    model_versions: list[str] = []
    table: list[str] = []


def load_attempts(folder: Path) -> list[Attempt]:
    return load_lines(Attempt, folder / "attempts.jsonl")


def open_attempt(what: Literal["judge", "compare"], entries: Sequence[Entry]) -> Attempt:
    """The attempt that is under way, or a new one if the judge or the labels have changed."""
    prompts = {question.value: prompt_print(question) for question in Question}
    shown = json.dumps([e.label.model_dump(mode="json") for e in entries], sort_keys=True)
    labels = hashlib.sha256(shown.encode()).hexdigest()[:12]
    earlier = [a for a in load_attempts(FOLDER) if a.what == what]
    if earlier and (earlier[-1].prompts, earlier[-1].labels) == (prompts, labels):
        return earlier[-1]
    return Attempt(
        what=what,
        number=len(earlier) + 1,
        date=dt.date.today(),
        prompts=prompts,
        labels=labels,
        answers=len(entries),
    )


def save_attempt(attempt: Attempt) -> None:
    others = [
        a for a in load_attempts(FOLDER) if (a.what, a.number) != (attempt.what, attempt.number)
    ]
    save_lines([*others, attempt], FOLDER / "attempts.jsonl")


def versions(judged: Iterable[Judged]) -> list[str]:
    return sorted({j.model_version for j in judged})


# Commands


def live_client() -> GeminiClient:
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        raise SetupError("GEMINI_API_KEY is not set")
    return GeminiClient(key, DailyCount(COUNT))


def missing(jobs: Iterable[Job], scorer: Scorer) -> int:
    return sum(
        not is_recorded(task, question, scorer.gemini("judge", task.id), repeat=repeat)
        for task, question, repeat in jobs
    )


def compare_requests(entries: Sequence[Entry], scorer: Scorer) -> int:
    """At most this many. A reply without claims needs fewer."""
    count = 0
    for name in SCORERS:
        for entry in entries:
            try:
                scorer.score(name, entry.task)
            except MissingRecording:
                count += REQUESTS[name]
    return count


def plan() -> None:
    scorer = Scorer()
    tuning, open_tuning = load_entries("tuning")
    test, unlabelled = load_entries("test")
    rows = {
        "tuning": missing(judge_jobs(tuning), scorer),
        "extras": missing([*repeat_jobs(tuning), *padded_jobs(tuning)], scorer),
        "compare": compare_requests(tuning, scorer),
        "test": missing(judge_jobs(test), scorer),
        "compare-test": compare_requests(test, scorer),
    }
    for name, count in rows.items():
        print(f"{name:13} {count:4} requests")
    total, used = sum(rows.values()), DailyCount(COUNT).used()
    left = REQUESTS_PER_DAY - used
    days = 1 + max(0, math.ceil((total - left) / REQUESTS_PER_DAY)) if total else 0
    print(
        f"{'all':13} {total:4} requests on {days} days. Sent today: {used} of {REQUESTS_PER_DAY}."
    )
    for half, count in (("tuning", open_tuning), ("test", unlabelled)):
        if count:
            print(f"{count} answers of the {half} half have no label. They are not counted here.")


def tuning(questions: Sequence[Question]) -> None:
    scorer = Scorer(live_client())
    entries = tuning_half()
    run(judge_jobs(entries, questions), scorer)
    print("\n".join(header("Question", verdict=False)))
    for question in questions:
        result = calibrate(pairs_of(entries, question, scorer))
        print(result.row(f"`{question}` {prompt_print(question)}", verdict=False))
    for question in questions:
        print(f"\nDifferent from the label, {question}:")
        for entry in entries:
            if question not in entry.label.judgements:
                continue
            judged, own = scorer.judge(entry.task, question), entry.label.judgements[question]
            if own.verdict not in (judged.verdict, Verdict.UNSURE):
                print(f"  {entry.task.id}: person {own.verdict} ({own.reason or 'no reason'})")
                print(f"    judge {judged.verdict}: {judged.reason}")


def extras() -> None:
    entries = tuning_half()
    scorer = Scorer(live_client())
    run([*judge_jobs(entries), *repeat_jobs(entries), *padded_jobs(entries)], scorer)
    for table in (repeat_table, padded_table, length_table):
        print("\n" + "\n".join(table(entries, scorer)))


def score_all(entries: Sequence[Entry], scorer: Scorer) -> None:
    for name in SCORERS:
        for number, entry in enumerate(entries, start=1):
            scorer.score(name, entry.task)
            if number % 25 == 0 or number == len(entries):
                print(f"  {name}: {number} of {len(entries)}", flush=True)


def compare() -> None:
    entries = tuning_half()
    scorer = Scorer(live_client())
    run(judge_jobs(entries, [Question.GROUNDED]), scorer)
    score_all(entries, scorer)
    print("\n".join(compare_table(entries, entries, scorer, verdict=False)))


def test() -> None:
    entries = test_entries()
    scorer = Scorer(live_client())
    attempt = open_attempt("judge", entries)
    save_attempt(attempt)
    print(f"Attempt {attempt.number} on the test half, {len(entries)} answers.")
    judged = run(judge_jobs(entries), scorer)
    table = judge_table(entries, scorer, verdict=True)
    found = {"complete": True, "table": table, "model_versions": versions(judged)}
    save_attempt(attempt.model_copy(update=found))
    print("\n".join(table))


def compare_test() -> None:
    entries = test_entries()
    if not any(a.what == "judge" and a.complete for a in load_attempts(FOLDER)):
        raise SetupError("run `judge.py test` first: the comparison shows the judge too")
    scorer = Scorer(live_client())
    tuning_entries = tuning_half()
    # The threshold must be fixed before the test half is scored.
    for name in SCORERS:
        threshold_of(name, tuning_entries, Scorer())
    attempt = open_attempt("compare", entries)
    save_attempt(attempt)
    print(f"Attempt {attempt.number} of the comparison, {len(entries)} answers.")
    score_all(entries, scorer)
    table = compare_table(entries, tuning_entries, scorer, verdict=True)
    save_attempt(attempt.model_copy(update={"complete": True, "table": table}))
    print("\n".join(table))


# Report


def render() -> str:
    """From recordings only. Fails with MissingRecording if one is missing."""
    scorer = Scorer()
    entries = tuning_half()
    judged = [scorer.judge(*job) for job in judge_jobs(entries)]
    lines = [
        "# Judge calibration",
        "",
        "Generated by `scripts/judge.py report`. Do not edit by hand.",
        "",
        f"- Model: `{JUDGE_MODEL}`. Version that Google returned: {', '.join(versions(judged))}",
        "- The bar and the rules are in [ADR 0006](adr/0006-judge-calibration.md), the design of"
        " the judge in [ADR 0007](adr/0007-llm-judge.md).",
        "- Each cell shows the count, the rate and the 95% Wilson interval. Many answers belong to"
        " the same case, so the intervals are too narrow.",
        "- **The judge's verdicts are for information only**, except for a question that meets the"
        " bar on the test half with the prompt that is in use now.",
        "",
        "## Test half",
        "",
    ]
    attempts = load_attempts(FOLDER)
    last = {attempt.what: attempt.number for attempt in attempts}
    if not attempts:
        lines += ["Not scored yet, so no question meets the bar.", ""]
    for attempt in attempts:
        state = "" if attempt.complete else " (not complete)"
        of = "Judge" if attempt.what == "judge" else "Comparison on `grounded`"
        lines += [f"### {of}, attempt {attempt.number}{state}", ""]
        lines += [f"{attempt.date}, {attempt.answers} answers.", "", *attempt.table, ""]
        current = attempt.number == last[attempt.what]
        prompts = {question.value: prompt_print(question) for question in Question}
        if current and attempt.prompts != prompts:
            lines += ["**The judge has changed since then, so this does not count for it.**", ""]
        elif current and attempt.complete:
            lines += _replayed(attempt, entries, scorer)
    lines += [
        "## Tuning half",
        "",
        "The prompts were improved on these answers, so the numbers are too good. They do not show"
        " whether the bar is met.",
        "",
        *judge_table(entries, scorer, verdict=False),
        "",
        *reread_lines(entries, scorer),
        "### Ragas and DeepEval on `grounded`",
        "",
        "Same model, same answers. The threshold with the highest kappa on this half was chosen.",
        "",
        *compare_table(entries, entries, scorer, verdict=False),
        "",
        "### The same question three times",
        "",
        f"{REPEATED_ANSWERS} answers, chosen by a seed.",
        "",
        *repeat_table(entries, scorer),
        "",
        "### Longer answers",
        "",
        "Friendly words that claim nothing were added to bad answers. If the judge favoured length,"
        " it would catch fewer of them.",
        "",
        *padded_table(entries, scorer),
        "",
        "The mistakes on the answers as they are, for shorter and longer ones:",
        "",
        *length_table(entries, scorer),
        "",
    ]
    return "\n".join(lines)


def _replayed(attempt: Attempt, tuning_entries: Sequence[Entry], scorer: Scorer) -> list[str]:
    """Nothing to add if the recordings still give the saved table."""
    entries = test_entries()
    if attempt.what == "judge":
        table = judge_table(entries, scorer, verdict=True)
    else:
        table = compare_table(entries, tuning_entries, scorer, verdict=True)
    if table != attempt.table:
        raise SetupError(f"attempt {attempt.number} ({attempt.what}) does not fit its recordings")
    return []


def write_report() -> None:
    REPORT.write_text(render(), encoding="utf-8", newline="\n")
    print(f"wrote {REPORT}")


def check() -> int:
    """Replay everything and compare with the report. It has no way to call a model."""
    try:
        text = render()
    except (MissingRecording, SetupError) as error:
        print(f"FAILED: {error}")
        return 1
    if not REPORT.exists() or REPORT.read_text(encoding="utf-8") != text:
        print(f"FAILED: {REPORT.name} does not fit the recordings and labels")
        return 1
    print("passed: the judge's recordings give the same report")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    actions: dict[str, Callable[[], None]] = {
        "plan": plan,
        "extras": extras,
        "compare": compare,
        "test": test,
        "compare-test": compare_test,
        "report": write_report,
    }
    for name in actions:
        commands.add_parser(name)
    commands.add_parser("check")
    command = commands.add_parser("tuning")
    command.add_argument("--question", action="append", choices=list(Question), type=Question)
    args = parser.parse_args()
    try:
        if args.command == "check":
            sys.exit(check())
        if args.command == "tuning":
            tuning(args.question or list(Question))
        else:
            actions[args.command]()
    except RecordingStopped as error:
        sys.exit(f"stopped: {error}. Everything so far is saved. Run the same command to continue.")
    except KeyboardInterrupt:
        sys.exit("\nstopped. Everything so far is saved. Run the same command to continue.")
    except (SetupError, MissingRecording) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
