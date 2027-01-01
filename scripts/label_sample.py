"""Choose the answers that a person labels, and record the ones from faulty agents.

Record the faulty answers, live:   uv run python scripts/label_sample.py record
Write the sample file again:       uv run python scripts/label_sample.py draw

`record` needs the database and Ollama. It deletes and reloads the store data. Every reply is saved
at once, so stop it at any time and run the same command to continue. At the end it writes
data/labels/answers.jsonl, which scripts/label_answers.py shows. It prints no check result, because
the person who runs it will label the answers.
"""

import argparse
import hashlib
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from evals import RECORDINGS, Recorded, SetupError, load_baseline, run_case, save_models
from golden_checks import World, catches, load_world

from support_agent_evals.agent import SMALL_MODEL
from support_agent_evals.code_checks import CaseRun
from support_agent_evals.faults import NO_FAULTS, ActiveFaults, Fault, switch_on
from support_agent_evals.gateway import (
    EMBEDDING_MODEL,
    ModelUnreachable,
    OllamaGateway,
    RecordingStopped,
)
from support_agent_evals.golden import Behaviour, Case, load_cases, load_held_out
from support_agent_evals.labels import (
    ANSWERS,
    BASELINE_SOURCE,
    SAMPLE,
    SampledAnswer,
    SampleItem,
    ToolUse,
    Turn,
    load_lines,
    save_lines,
)

# Changing the seed or a size changes the sample, and labels would no longer fit.
SEED = "labels-2026"
BASELINE_SIZE = 90
# The small model is last, so that Ollama changes the chat model only once.
FAULTY_SIZES = {
    Fault.OUTDATED_POLICY: 15,
    Fault.NO_IDK_RULE: 15,
    Fault.NO_SOURCE_RULE: 15,
    Fault.SMALL_MODEL: 15,
}

# Added on 2026-12-31, because the test half had too few bad answers (ADR 0006). A source with two
# faults joins them with "/", in the order of the alphabet, as the recording folders do.
ADDED_SOURCES = (
    "no_idk_rule",
    "no_source_rule",
    "no_idk_rule/no_source_rule",
    "small_model",
    "no_idk_rule/small_model",
    "no_source_rule/small_model",
)

Half = Literal["tuning", "test"]


def faults_of(source: str) -> ActiveFaults:
    return NO_FAULTS if source == BASELINE_SOURCE else switch_on(*source.split("/"))


def _hash(*parts: str) -> str:
    return hashlib.sha256(":".join((SEED, *parts)).encode()).hexdigest()


def draw(cases: Sequence[Case], held_out: Sequence[str], world: World) -> list[SampleItem]:
    """Choose, split and order the answers by hashes of the seed. Held-out cases stay unseen.

    Every case with a faulty answer is also in with its baseline answer.
    """
    pool = {case.id: case for case in cases if case.id not in held_out}
    chosen: list[tuple[str, str]] = []  # source, case id
    for fault, size in FAULTY_SIZES.items():
        # The small model has no particular cases: it may be worse at any of them.
        fits = [
            case.id
            for case in pool.values()
            if fault is Fault.SMALL_MODEL or catches(case, fault, world)
        ]
        if len(fits) < size:
            raise ValueError(f"only {len(fits)} cases for {fault}")
        chosen += [(fault.value, i) for i in sorted(fits, key=lambda i: _hash(fault, i))[:size]]
    paired = {case_id for _, case_id in chosen}
    ranked = sorted(pool, key=lambda i: (i not in paired, _hash(BASELINE_SOURCE, i)))
    if not len(paired) <= BASELINE_SIZE <= len(pool):
        raise ValueError(f"cannot choose {BASELINE_SIZE} baseline answers")
    chosen += [(BASELINE_SOURCE, case_id) for case_id in ranked[:BASELINE_SIZE]]

    halves = split(chosen, pool)
    chosen.sort(key=lambda item: _hash("order", *item))
    return [
        SampleItem(id=f"answer-{n:03}", case_id=case_id, source=source, half=halves[case_id])
        for n, (source, case_id) in enumerate(chosen, start=1)
    ]


def draw_more(sample: Sequence[SampleItem], cases: Sequence[Case]) -> list[SampleItem]:
    """Every version that is not in the sample yet of the `say_unknown` cases in the test half.

    All of them are taken, so there is nothing to choose. The seed gives the order. They come after
    the first answers, whose ids must not change.
    """
    halves = {item.case_id: item.half for item in sample}
    taken = {(item.source, item.case_id) for item in sample}
    new = [
        (source, case.id)
        for source in ADDED_SOURCES
        for case in cases
        if halves.get(case.id) == "test"
        and case.expected_behaviour is Behaviour.SAY_UNKNOWN
        and (source, case.id) not in taken
    ]
    new.sort(key=lambda item: _hash("order", *item))
    return [
        SampleItem(id=f"answer-{n:03}", case_id=case_id, source=source, half="test")
        for n, (source, case_id) in enumerate(new, start=len(sample) + 1)
    ]


def split(chosen: Sequence[tuple[str, str]], cases: dict[str, Case]) -> dict[str, Half]:
    """Case id to half. All versions of a case, and both cases of a golden pair, stay together.

    One group after the other goes to the half that keeps every source, and the cases that must say
    "I don't know", most evenly spread. Large groups go first, because small ones can even them out.
    """
    groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for source, case_id in chosen:
        pair = cases[case_id].pair
        groups[pair.id if pair else case_id].append((source, case_id))
    ahead: Counter[str] = Counter()  # Per stratum: answers in the tuning half minus the test half.
    halves: dict[str, Half] = {}
    for name in sorted(groups, key=lambda name: (-len(groups[name]), _hash("split", name))):
        strata = Counter(source for source, _ in groups[name])
        strata["say_unknown"] = sum(
            cases[case_id].expected_behaviour is Behaviour.SAY_UNKNOWN
            for _, case_id in groups[name]
        )
        lead = sum(ahead[stratum] * count for stratum, count in strata.items())
        to_test = lead > 0 or (lead == 0 and int(_hash("tie", name), 16) % 2 == 1)
        for stratum, count in strata.items():
            ahead[stratum] += -count if to_test else count
        for _, case_id in groups[name]:
            halves[case_id] = "test" if to_test else "tuning"
    return halves


def composition(sample: Sequence[SampleItem], cases: dict[str, Case]) -> str:
    lines = ["| Source | Tuning | Test | Total |", "|---|---|---|---|"]
    unknown = {i for i, case in cases.items() if case.expected_behaviour is Behaviour.SAY_UNKNOWN}
    rows = {
        source: [item for item in sample if item.source == source]
        for source in dict.fromkeys((BASELINE_SOURCE, *map(str, FAULTY_SIZES), *ADDED_SOURCES))
    }
    rows["**All**"] = list(sample)
    rows["Of these, `say_unknown` cases"] = [item for item in sample if item.case_id in unknown]
    for name, items in rows.items():
        halves = Counter(item.half for item in items)
        lines.append(f"| {name} | {halves['tuning']} | {halves['test']} | {len(items)} |")
    return "\n".join(lines)


def to_answer(item: SampleItem, case: Case, run: CaseRun) -> SampledAnswer:
    if run.not_run is not None:
        return SampledAnswer(id=item.id, date=case.date, not_run=run.not_run)
    turns = tuple(
        Turn(
            question=answer.trace.question,
            tool_calls=tuple(
                ToolUse(name=call.name, arguments=call.arguments, result=call.result)
                for call in answer.trace.tool_calls
            ),
            reply=answer.text,
        )
        for answer in run.answers
    )
    return SampledAnswer(id=item.id, date=case.date, turns=turns)


def estimate_minutes(items: Sequence[SampleItem], folder: Path) -> float | None:
    """From the time of the same cases in the baseline. A case with a recording counts as done."""
    baseline = load_baseline()
    if baseline is None:
        return None
    left = [i for i in items if not (folder / i.source / f"{i.case_id}.jsonl").exists()]
    return sum(baseline.cases[item.case_id].model_seconds for item in left) / 60


def record(
    sample: Sequence[SampleItem],
    cases: dict[str, Case],
    live: OllamaGateway,
    folder: Path = RECORDINGS,
    path: Path = ANSWERS,
) -> int:
    """Record what is missing, then write all answers. Baseline answers are only replayed.

    An answer that is already in the file stays as it is, because it may have a label.
    """
    answers = {a.id: a for a in load_lines(SampledAnswer, path) if a.not_run is None}
    missing = [item for item in sample if item.id not in answers]
    faulty = sorted(
        (item for item in missing if item.source != BASELINE_SOURCE),
        # The small model is last, so that Ollama changes the chat model only once.
        key=lambda item: (Fault.SMALL_MODEL in faults_of(item.source), item.source),
    )
    if not missing:
        print("Every answer is recorded.")
        return 0
    try:
        save_models(folder, live)
        for source in sorted({item.source for item in faulty}):
            if Fault.SMALL_MODEL in faults_of(source):
                save_models(folder / source, live, (SMALL_MODEL, EMBEDDING_MODEL))
        minutes = estimate_minutes(faulty, folder)
        if minutes is not None:
            print(f"About {minutes:.0f} minutes in the models, if they are as fast as before.")
        for number, item in enumerate(faulty, start=1):
            run, live_calls = run_case(
                cases[item.case_id], Recorded(folder, live), faults_of(item.source)
            )
            answers[item.id] = to_answer(item, cases[item.case_id], run)
            outcome = "done" if run.not_run is None else f"NO ANSWER: {run.not_run}"
            print(f"[{number}/{len(faulty)}] {outcome} ({live_calls} live calls)", flush=True)
    except (ModelUnreachable, RecordingStopped) as error:
        print(f"stopped: {error}\nStart Ollama and run the same command to continue.")
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Run the same command to continue.")
        return 1

    for item in missing:
        if item.source == BASELINE_SOURCE:
            run, _ = run_case(cases[item.case_id], Recorded(folder), NO_FAULTS)
            if run.missing_recording:
                raise SetupError(f"{item.case_id}: {run.not_run}")
            answers[item.id] = to_answer(item, cases[item.case_id], run)
    save_lines((answers[item.id] for item in sample), path)
    failed = [answer for answer in answers.values() if answer.not_run is not None]
    print(f"wrote {path}: {len(answers) - len(failed)} answers to label")
    if failed:
        print(
            f"{len(failed)} have no answer. The same command tries them again. If that does not"
            " help, they stay out of the labelling."
        )
    return int(bool(failed))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["record", "draw"])
    args = parser.parse_args()
    cases = {case.id: case for case in load_cases()}
    if args.command == "draw":
        sample = draw(list(cases.values()), load_held_out(), load_world())
        sample += draw_more(sample, list(cases.values()))
        save_lines(sample, SAMPLE)
        print(f"wrote {SAMPLE}\n\n{composition(sample, cases)}")
        minutes = estimate_minutes([i for i in sample if i.source != BASELINE_SOURCE], RECORDINGS)
        if minutes is not None:
            print(f"\nLeft to record: about {minutes:.0f} minutes in the models.")
        return
    try:
        sys.exit(record(load_lines(SampleItem, SAMPLE), cases, OllamaGateway()))
    except (SetupError, ModelUnreachable) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
