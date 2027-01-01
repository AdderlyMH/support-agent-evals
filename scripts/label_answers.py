"""Label the sampled answers by hand, one at a time. Read docs/judge-rubric.md first.

First `grounded`, for every answer:     uv run python scripts/label_answers.py grounded
Then the other questions, or continue:  uv run python scripts/label_answers.py
See one answer again and change it:     uv run python scripts/label_answers.py --id answer-012
Label 20 of them a second time:         uv run python scripts/label_answers.py again

Each answer is saved at once in data/labels/, so you can stop at any time. Needs no database and no
model. Where an answer comes from and what the code checks said is not shown.

`grounded` shows no older label, no id and no expected facts, and mixes the order. The labels it
replaces stay in labels.jsonl, and at the end it says how many verdicts changed.
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval_report import rate
from review_cases import WIDTH, bullets, wrap

from support_agent_evals.golden import Case, load_cases
from support_agent_evals.labels import (
    ANSWERS,
    FIRST_LABELS,
    GROUNDED_LABELS,
    QUESTIONS,
    SAMPLE,
    SECOND_LABELS,
    Judgement,
    Label,
    Question,
    SampledAnswer,
    SampleItem,
    Turn,
    Verdict,
    final_labels,
    fingerprint,
    load_labels,
    load_lines,
    questions_for,
    save_labels,
)

SECOND_LOOK = 20
SECOND_LOOK_SEED = "second-look-2026"
GROUNDED_SEED = "grounded-2026"


@dataclass(frozen=True)
class Task:
    """All that the tool knows about an answer. The source and the half are not in it."""

    answer: SampledAnswer
    case: Case

    @property
    def id(self) -> str:
        return self.answer.id

    @property
    def shown(self) -> str:
        return fingerprint(self.answer, self.case)


def load_tasks(sample_path: Path = SAMPLE, answers_path: Path = ANSWERS) -> list[Task]:
    """In the labelling order, without the answers that could not be recorded."""
    sample = load_lines(SampleItem, sample_path)
    answers = {answer.id: answer for answer in load_lines(SampledAnswer, answers_path)}
    if not answers:
        sys.exit("There are no answers yet. Run: uv run python scripts/label_sample.py record")
    if answers.keys() != {item.id for item in sample}:
        sys.exit(f"{answers_path.name} does not fit {sample_path.name}. Run label_sample.py record")
    cases = {case.id: case for case in load_cases()}
    return [
        Task(answers[item.id], cases[item.case_id])
        for item in sample
        if answers[item.id].not_run is None
    ]


# What the person sees


def _lines(text: str, indent: str) -> Iterator[str]:
    for line in text.split("\n"):
        yield wrap(line, indent) if line.strip() else ""


def _values(result: Mapping[str, Any]) -> Iterator[str]:
    for name, value in result.items():
        if isinstance(value, list):
            yield f"      {name}:"
            for item in value:
                fields = item.items() if isinstance(item, dict) else [("", item)]
                text = ", ".join(f"{k}: {_text(v)}" for k, v in fields)
                yield wrap(text, "          ", "        - ")
        else:
            yield wrap(f"{name}: {_text(value)}", "        ", "      ")


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def describe(task: Task) -> str:
    """The conversation, what the agent looked up, and the expectations."""
    return "\n".join([conversation(task.answer), "\n" + "-" * WIDTH, expectations(task.case)])


def expectations(case: Case) -> str:
    return "\n".join(
        [
            *bullets("Expected facts", list(case.expected_facts)),
            *bullets("Forbidden statements", list(case.forbidden_statements) or ["none"]),
        ]
    )


def conversation(answer: SampledAnswer, *, lookups: bool = True) -> str:
    """Without `lookups`, only what the customer and the agent said.

    Documents are called A, B and so on. Their ids and titles would show that the agent was given an
    outdated policy.
    """
    letters: dict[str, str] = {}
    passages: dict[tuple[str, str], int] = {}

    def hide_ids(text: str) -> str:
        def replace(match: re.Match[str]) -> str:
            ids = [part.strip() for part in match[1].split(",")]
            if not all(i in letters for i in ids):
                return match[0]
            return "[" + ", ".join(f"document {letters[i]}" for i in ids) + "]"

        text = re.sub(r"\[([^\[\]]+)\]", replace, text)
        for document_id in letters:
            if "-" in document_id:  # The others are ordinary words, such as "returns".
                text = text.replace(document_id, f"document {letters[document_id]}")
        return text

    def show_passage(passage: Mapping[str, Any]) -> Iterator[str]:
        letter = letters.setdefault(passage["document_id"], chr(ord("A") + len(letters)))
        key = (passage["document_id"], passage["heading"])
        if key in passages:
            yield f"      Passage {passages[key]} (document {letter}): shown above"
            return
        passages[key] = len(passages) + 1
        heading = f", {passage['heading']}" if passage["heading"] else ""
        yield f"      Passage {passages[key]} (document {letter}{heading}):"
        yield wrap(passage["text"], "        ")

    def show_lookups(turn: Turn) -> list[str]:
        shown = []
        for call in turn.tool_calls:
            arguments = ", ".join(f"{k}: {_text(v)}" for k, v in call.arguments.items())
            shown.append(wrap(f"{call.name} ({arguments})", "      ", "    > "))
            if "passages" in call.result:
                for passage in call.result["passages"]:
                    shown += show_passage(passage)
            else:
                shown += _values(call.result)
        return shown

    lines = [f"The agent was told that today is {answer.date}."]
    for n, turn in enumerate(answer.turns, start=1):
        lines += [f"\nCUSTOMER ({n})", *_lines(turn.question, "  ")]
        used = show_lookups(turn)  # Also without `lookups`, because it gives the letters.
        if lookups:
            lines.append(f"\n  What the agent looked up or did before reply {n}:")
            lines += used or ["    nothing"]
        lines += [f"\nAGENT, REPLY {n}", *_lines(hide_ids(turn.reply), "  ")]
    return "\n".join(lines)


# Asking


class Back(Exception):
    pass


VERDICTS = {
    **dict.fromkeys(("y", "yes"), Verdict.YES),
    **dict.fromkeys(("n", "no"), Verdict.NO),
    **dict.fromkeys(("u", "unsure"), Verdict.UNSURE),
}


def ask_question(question: Question, before: Judgement | None) -> Judgement:
    """Raises Back to go back and EOFError to quit."""
    print(f"\n{question.replace('_', ' ').upper()}: {QUESTIONS[question]}")
    keep = ""
    if before:
        print(f"  Your label: {before.verdict}. {before.reason}".rstrip())
        keep = ", Enter to keep"
    while True:
        answer = input(f"[y]es, [n]o, [u]nsure, [b]ack or [q]uit{keep}? ").strip().lower()
        if before and not answer:
            return before
        if answer in {"b", "back"}:
            raise Back
        if answer in {"q", "quit"}:
            raise EOFError
        if answer not in VERDICTS:
            continue
        verdict = VERDICTS[answer]
        optional = " (Enter for none)" if verdict is Verdict.YES else ""
        reason = input(f"Why, in a few words{optional}? ").strip()
        if reason or verdict is Verdict.YES:
            return Judgement(verdict=verdict, reason=reason)
        print("No and unsure need a reason.")


def ask_label(task: Task, before: Label | None, questions: Sequence[Question]) -> Label:
    """Ask these questions and keep the other judgements.

    Raises Back when the person goes back from the first one.
    """
    given = dict(before.judgements) if before else {}
    n = 0
    while n < len(questions):
        try:
            given[questions[n]] = ask_question(questions[n], given.get(questions[n]))
            n += 1
        except Back:
            if n == 0:
                raise
            n -= 1
    return Label(
        id=task.id, shown=task.shown, judgements={q: given[q] for q in Question if q in given}
    )


def all_questions(task: Task) -> list[Question]:
    return questions_for(task.case)


def other_questions(task: Task) -> list[Question]:
    return [question for question in all_questions(task) if question is not Question.GROUNDED]


def label(
    tasks: Sequence[Task],
    path: Path,
    *,
    start: int | None = None,
    name: bool = True,
    questions: Callable[[Task], list[Question]] = all_questions,
    show: Callable[[Task], str] = describe,
) -> int:
    """Ask for each answer that has no label, save each one, and return how many are labelled.

    With `start`, begin at that place even if it has a label. Without `name`, the id is not shown.
    """
    labels, stale = load_labels(path, {task.id: task.shown for task in tasks})
    if stale:
        print(f"{len(stale)} labels do not fit what is shown now. These answers are asked again.")

    def next_open() -> int | None:
        return next((n for n, task in enumerate(tasks) if task.id not in labels), None)

    place = next_open() if start is None else start
    try:
        while place is not None:
            task = tasks[place]
            title = f"ANSWER {place + 1} of {len(tasks)}" + (f"   {task.id}" if name else "")
            print(f"\n{'=' * WIDTH}\n{title}   labelled so far: {len(labels)}\n{show(task)}")
            try:
                labels[task.id] = ask_label(task, labels.get(task.id), questions(task))
            except Back:
                if place == 0:
                    print("This is the first answer.")
                place = max(place - 1, 0)
                continue
            save_labels(labels, path)
            print("Saved.")
            # The next one without a label. At the end, any that was left out.
            later = [n for n in range(place + 1, len(tasks)) if tasks[n].id not in labels]
            place = later[0] if later else next_open()
    except (EOFError, KeyboardInterrupt):
        print("\nStopped. Run the same command to continue.")
    return len(labels)


# `grounded` again, for every answer


def label_grounded(
    tasks: Sequence[Task], first: Path = FIRST_LABELS, grounded: Path = GROUNDED_LABELS
) -> bool:
    """Ask only for `grounded` and say whether all are done. Never writes to the first labels.

    The order is mixed, because the answers added last all come from faulty agents.
    """

    def place(task: Task) -> str:
        return hashlib.sha256(f"{GROUNDED_SEED}:{task.id}".encode()).hexdigest()

    done = label(
        sorted(tasks, key=place),
        grounded,
        name=False,
        questions=lambda task: [Question.GROUNDED],
        show=lambda task: conversation(task.answer),  # An expected fact is no matter of `grounded`.
    )
    if done < len(tasks):
        print(f"{done} of {len(tasks)} done. The number of changes comes when all are done.")
        return False
    print("\n" + "\n".join(grounded_changes(tasks, first, grounded)))
    return True


def grounded_changes(tasks: Sequence[Task], first: Path, grounded: Path) -> list[str]:
    """How many verdicts are different from the first labels. Names no answer."""
    prints = {task.id: task.shown for task in tasks}
    before, _ = load_labels(first, prints)
    after, _ = load_labels(grounded, prints)
    both = [
        (before[i].judgements[Question.GROUNDED].verdict, after[i].judgements[Question.GROUNDED])
        for i in prints
        if i in before and i in after and Question.GROUNDED in before[i].judgements
    ]
    changes = Counter((old, new.verdict) for old, new in both if old is not new.verdict)
    lines = [f"`grounded` changed in {changes.total()} of {len(both)} answers labelled before."]
    lines += [f"- {old} to {new}: {n}" for (old, new), n in sorted(changes.items())]
    return lines


# The second look


def choose_again(tasks: Sequence[Task], labelled: Mapping[str, Label], second: Path) -> list[Task]:
    """The answers for the second look, in their own order. A started round keeps its answers."""
    prints = {task.id: task.shown for task in tasks}
    started, _ = load_labels(second, prints)

    def key(task: Task) -> tuple[bool, str]:
        order = hashlib.sha256(f"{SECOND_LOOK_SEED}:{task.id}".encode()).hexdigest()
        return task.id not in started, order

    return sorted((task for task in tasks if task.id in labelled), key=key)[:SECOND_LOOK]


def agreement(tasks: Sequence[Task], before: Mapping[str, Label], second: Path) -> str:
    """How often both labels are the same. Unsure is an answer of its own here."""
    prints = {task.id: task.shown for task in tasks}
    after, _ = load_labels(second, prints)
    lines = ["The same answer both times (rate and 95% Wilson interval):"]
    changes = []
    for question in Question:
        same = []
        for task in tasks:
            if question not in questions_for(task.case):
                continue
            old = before[task.id].judgements[question]
            new = after[task.id].judgements[question]
            same.append(old.verdict is new.verdict)
            if old.verdict is not new.verdict:
                changes.append(
                    f"  {task.id}, {question}: first {old.verdict} ({old.reason or 'no reason'}),"
                    f" then {new.verdict} ({new.reason or 'no reason'})"
                )
        lines.append(f"  {question}: {rate(same)}")
    if changes:
        lines += ["\nDifferent answers:", *changes]
    return "\n".join(lines)


def look_again(
    tasks: Sequence[Task],
    first: Path = FIRST_LABELS,
    grounded: Path = GROUNDED_LABELS,
    second: Path = SECOND_LABELS,
) -> int:
    labels = final_labels({task.id: task.shown for task in tasks}, first, grounded)
    chosen = choose_again(tasks, labels, second)
    if len(chosen) < SECOND_LOOK:
        print(f"Label at least {SECOND_LOOK} answers first. There are {len(chosen)}.")
        return 1
    done = label(chosen, second, name=False)
    if done < len(chosen):
        print(f"{done} of {len(chosen)} done. The result comes when all are done.")
        return 0
    print("\n" + agreement(chosen, labels, second))
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", nargs="?", choices=["grounded", "again"])
    parser.add_argument(
        "--id", help="ask the other questions of this answer, even if it has a label"
    )
    args = parser.parse_args()
    if args.command and args.id:
        parser.error("--id goes without a command")
    tasks = load_tasks()
    if args.command == "again":
        sys.exit(look_again(tasks))
    if args.command == "grounded":
        label_grounded(tasks)
        return
    label_others(tasks, args.id)


def label_others(
    tasks: Sequence[Task],
    answer_id: str | None = None,
    first: Path = FIRST_LABELS,
    grounded: Path = GROUNDED_LABELS,
) -> None:
    """Everything but `grounded`. Its pass comes first, because this shows the expected facts."""
    again, _ = load_labels(grounded, {task.id: task.shown for task in tasks})
    if len(again) < len(tasks):
        sys.exit(
            f"`grounded` has {len(again)} of {len(tasks)} labels. Finish it first:"
            " uv run python scripts/label_answers.py grounded"
        )
    places = {task.id: n for n, task in enumerate(tasks)}
    if answer_id and answer_id not in places:
        sys.exit(f"there is no answer {answer_id}")
    start = places[answer_id] if answer_id else None
    done = label(tasks, first, start=start, questions=other_questions)
    print(f"{done} of {len(tasks)} answers are labelled.")


if __name__ == "__main__":
    main()
