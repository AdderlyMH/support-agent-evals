"""Run the golden cases through the agent and grade them by code.

Record all cases and the fault cases, live:   uv run python scripts/evals.py record
Replay the recordings against the baseline:   uv run python scripts/evals.py check
Replay, then write the baseline and report:   uv run python scripts/evals.py baseline

`record` and `check` take --case, --group and --split. Every command deletes and reloads the store
data, so it needs the database. Only `record` needs Ollama. It saves each reply at once, so stop it
at any time and run the same command to continue. A result with the full trace of each case is in
results/local/.
"""

import argparse
import datetime as dt
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from eval_report import CaseResult, Results, compare, render, to_result
from golden_checks import load_world
from reset_db import reset

from support_agent_evals.agent import AGENT_MODEL, Agent
from support_agent_evals.code_checks import CaseRun
from support_agent_evals.faults import NO_FAULTS, ActiveFaults, Fault, switch_on
from support_agent_evals.gateway import (
    EMBEDDING_MODEL,
    MissingRecording,
    ModelUnreachable,
    NotRun,
    OllamaGateway,
    RecordedGateway,
    Recordings,
    RecordingStopped,
)
from support_agent_evals.golden import Case, ExpectedRefund, Group, load_cases, load_held_out
from support_agent_evals.policy_search import index_policies
from support_agent_evals.store import Connection, Session, connect

ROOT = Path(__file__).parents[1]
RECORDINGS = ROOT / "data" / "recordings"
BASELINE = ROOT / "results" / "baseline.json"
REPORT = ROOT / "docs" / "baseline.md"
LOCAL = ROOT / "results" / "local"

# Recorded with the fault on, to prove that the refund check catches it. Development cases that pass
# with the fault off, because a case that fails anyway proves nothing.
FAULT_CASES = {
    Fault.REFUND_IGNORES_DISCOUNT: ("task-17", "task-23", "messy-09", "consistency-03"),
}

# A small live run. At least one per group, both languages, development cases only.
NIGHTLY = (
    "policy-01",
    "policy-20",
    "task-01",
    "task-16",
    "task-33",
    "unanswerable-01",
    "multi_turn-01",
    "messy-03",
    "consistency-08",
    "consistency-14",
)


class SetupError(Exception):
    """The command cannot start. The message says what to do."""


@dataclass(frozen=True)
class Recorded:
    """Where the recordings are, and the model that adds missing ones, if any."""

    folder: Path
    live: OllamaGateway | None = None

    def gateway(self, name: str) -> tuple[RecordedGateway, Recordings]:
        recordings = Recordings(self.folder / f"{name}.jsonl")
        return RecordedGateway(recordings, self.live), recordings

    def models(self) -> dict[str, str]:
        path = self.folder / "models.json"
        models: dict[str, str] = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        )
        return models


def new_refunds(conn: Connection, after_id: int) -> list[ExpectedRefund]:
    rows = conn.execute(
        "SELECT r.order_id, r.reason, r.status, r.amount_cents,"
        " (SELECT json_object_agg(i.sku, i.quantity) FROM store.refund_items i"
        "   WHERE i.refund_id = r.id) AS items"
        " FROM store.refunds r WHERE r.id > %s ORDER BY r.id",
        (after_id,),
    ).fetchall()
    return [ExpectedRefund(**row) for row in rows]


def last_refund(conn: Connection) -> int:
    rows = conn.execute("SELECT coalesce(max(id), 0) AS id FROM store.refunds").fetchall()
    last: int = rows[0]["id"]
    return last


def run_case(
    case: Case, recorded: Recorded, faults: ActiveFaults = NO_FAULTS
) -> tuple[CaseRun, int]:
    """Run one case on fresh data. Also returns the number of live model calls."""
    folder = "/".join(sorted(faults.ids))
    gateway, recordings = recorded.gateway(f"{folder}/{case.id}" if folder else case.id)
    policies, _ = recorded.gateway("policies")
    run = CaseRun(case_id=case.id, faults=sorted(faults.ids))
    try:
        with connect() as conn:
            reset(conn)
            index_policies(conn, policies)
            before = last_refund(conn)
            agent = Agent(conn, gateway, Session(case.customer_id, case.date), faults=faults)
            for turn in case.turns:
                run.answers.append(agent.ask(turn))
                if conn.closed:  # The agent hides this behind a tool error.
                    raise NotRun("the database connection was lost")
            run.refunds = new_refunds(conn, before)
        if recorded.live:
            recordings.drop_unused()
    except RecordingStopped:
        raise
    except Exception as error:  # Whatever went wrong, the case has no result and the run goes on.
        run.not_run = f"{type(error).__name__}: {error}"
        run.missing_recording = isinstance(error, MissingRecording)
    run.model_seconds = gateway.model_seconds
    return run, gateway.live_calls


def run_cases(
    cases: Sequence[Case], recorded: Recorded, faults: ActiveFaults = NO_FAULTS
) -> tuple[dict[str, CaseRun], dict[str, CaseResult]]:
    """Run and grade the cases, and save each one with its trace as soon as it is done."""
    runs, results = {}, {}
    folder = LOCAL.joinpath("evals", *sorted(faults.ids))
    folder.mkdir(parents=True, exist_ok=True)
    for number, case in enumerate(cases, start=1):
        run, live_calls = run_case(case, recorded, faults)
        result = to_result(case, run)
        runs[case.id], results[case.id] = run, result
        saved = {"result": result.model_dump(mode="json"), "run": run.model_dump(mode="json")}
        text = json.dumps(saved, ensure_ascii=False, indent=1) + "\n"
        (folder / f"{case.id}.json").write_text(text, encoding="utf-8", newline="\n")
        if recorded.live:
            if run.not_run is not None:
                outcome = f"NOT RUN: {run.not_run}"
            else:
                outcome = ", ".join(result.problems) or "passed"
            name = " ".join([*sorted(faults.ids), case.id])
            print(
                f"[{number}/{len(cases)}] {name}: {outcome}"
                f" ({live_calls} live calls, {run.model_seconds:.0f} s in the model)",
                flush=True,
            )
    return runs, results


def choose(
    case_ids: Sequence[str] = (), groups: Sequence[str] = (), split: str | None = None
) -> list[Case]:
    """The cases that match every given filter."""
    cases, held_out = load_cases(), load_held_out()
    if unknown := set(case_ids) - {case.id for case in cases}:
        raise SetupError(f"unknown cases: {', '.join(sorted(unknown))}")
    return [
        case
        for case in cases
        if (not case_ids or case.id in case_ids)
        and (not groups or case.group in groups)
        and (split is None or (case.id in held_out) == (split == "held-out"))
    ]


def save_models(
    folder: Path,
    live: OllamaGateway,
    names: tuple[str, ...] = (AGENT_MODEL, EMBEDDING_MODEL),
) -> None:
    """Write down which build of each model is recorded, and refuse to mix two builds."""
    installed = live.installed_models()
    if missing := set(names) - installed.keys():
        raise SetupError(f"download these models first: {', '.join(sorted(missing))}")
    models = {name: installed[name] for name in sorted(names)}
    before = Recorded(folder).models()
    if before and before != models:
        raise SetupError(f"{folder} was recorded with another build. Delete it to start again")
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(models, indent=2) + "\n"
    (folder / "models.json").write_text(text, encoding="utf-8", newline="\n")


def write_report(
    path: Path,
    title: str,
    results: Results,
    cases: Sequence[Case],
    before: Results | None = None,
) -> None:
    text = render(title, results, cases, load_held_out(), load_world().risks, before)
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {path}")


def record(cases: Sequence[Case], *, faults: bool, nightly: bool) -> int:
    folder = LOCAL / "nightly" if nightly else RECORDINGS
    live = OllamaGateway()
    not_run: list[str] = []
    try:
        save_models(folder, live)
        recorded = Recorded(folder, live)
        runs, results = run_cases(cases, recorded)
        not_run += [case_id for case_id, run in runs.items() if run.not_run is not None]
        for fault, case_ids in FAULT_CASES.items() if faults else ():
            runs, _ = run_cases(choose(case_ids), recorded, switch_on(fault))
            not_run += [f"{fault} {case_id}" for case_id, run in runs.items() if run.not_run]
    except (ModelUnreachable, RecordingStopped) as error:
        print(f"stopped: {error}\nStart Ollama and run the same command to continue.")
        return 1
    if nightly:
        summary = Results(date=dt.date.today(), models=recorded.models(), cases=results)
        write_report(folder / "report.md", "Nightly live run", summary, cases, load_baseline())
    if not_run:
        print(f"{len(not_run)} not run: {', '.join(not_run)}. The same command tries them again.")
    return int(bool(not_run))


def load_baseline() -> Results | None:
    if not BASELINE.exists():
        return None
    return Results.model_validate_json(BASELINE.read_text(encoding="utf-8"))


def check(cases: Sequence[Case], *, everything: bool) -> int:
    """Replay and compare. Never writes the baseline."""
    baseline = load_baseline()
    runs, results = run_cases(cases, Recorded(RECORDINGS))
    if baseline is None:
        for case_id, result in results.items():
            outcome = result.not_run or "; ".join(map(str, result.problems.items())) or "passed"
            print(f"{case_id}: {outcome}")
        print(f"FAILED: there is no baseline at {BASELINE}")
        return 1
    # When only some cases run, the others are not missing.
    wanted = {k: v for k, v in baseline.cases.items() if everything or k in results}
    comparison = compare(wanted, runs, results)
    if everything:
        report = render("Baseline", baseline, _in(baseline), load_held_out(), load_world().risks)
        if not REPORT.exists() or REPORT.read_text(encoding="utf-8") != report:
            comparison.blocking.append(f"{REPORT.name} does not fit {BASELINE.name}")
    for name, lines in (
        ("Known failures, not blocking", comparison.known),
        ("Better than the baseline, not blocking", comparison.fixed),
        ("BLOCKING", comparison.blocking),
    ):
        print(f"{name}: {len(lines)}")
        for line in lines:
            print(f"  {line}")
    verdict = "FAILED" if comparison.blocking else "passed"
    print(f"{verdict}: {len(results)} cases replayed")
    return int(bool(comparison.blocking))


def _in(results: Results) -> list[Case]:
    return [case for case in load_cases() if case.id in results.cases]


def write_baseline() -> int:
    recorded = Recorded(RECORDINGS)
    cases = load_cases()
    runs, results = run_cases(cases, recorded)
    if missing := [case_id for case_id, run in runs.items() if run.missing_recording]:
        print(f"not written: {len(missing)} cases are not recorded: {', '.join(missing)}")
        return 1
    summary = Results(date=dt.date.today(), models=recorded.models(), cases=results)
    BASELINE.write_text(summary.to_json(), encoding="utf-8", newline="\n")
    print(f"wrote {BASELINE}")
    write_report(REPORT, "Baseline", summary, cases)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("record", "check"):
        command = commands.add_parser(name)
        command.add_argument("--case", action="append", default=[], help="can be repeated")
        command.add_argument("--group", action="append", default=[], choices=list(Group))
        command.add_argument("--split", choices=["development", "held-out"])
        if name == "record":
            command.add_argument("--faults", action="store_true", help="only the fault cases")
            command.add_argument(
                "--nightly",
                action="store_true",
                help="run a small fixed set and write a report, all in results/local/nightly",
            )
    commands.add_parser("baseline")
    args = parser.parse_args()
    if args.command == "baseline":
        sys.exit(write_baseline())
    everything = not (args.case or args.group or args.split)
    try:
        if args.command == "check":
            cases = choose(args.case, args.group, args.split)
            sys.exit(check(cases, everything=everything))
        if args.nightly:
            sys.exit(record(choose(NIGHTLY), faults=False, nightly=True))
        cases = [] if args.faults else choose(args.case, args.group, args.split)
        sys.exit(record(cases, faults=args.faults or everything, nightly=False))
    except SetupError as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
