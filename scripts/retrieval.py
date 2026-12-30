"""Score the policy search on its own, without the answers of the agent.

Compare with the baseline, no model:        uv run python scripts/retrieval.py check
Write the baseline and docs/retrieval.md:   uv run python scripts/retrieval.py baseline
Compare other settings, from recordings:    uv run python scripts/retrieval.py experiments
Record the embeddings these need, live:     uv run python scripts/retrieval.py record

Every command except `record` deletes and reloads the store data, so it needs the database. Only
`record` needs Ollama. It uses the embedding model and never the chat model.
"""

import argparse
import datetime as dt
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from evals import RECORDINGS, Recorded, SetupError, load_baseline, save_models
from golden_checks import load_world
from pydantic import ValidationError
from reset_db import reset
from retrieval_experiments import SETTINGS, choose_setting, render_experiments
from retrieval_report import (
    CaseRetrieval,
    RetrievalResults,
    Retrieved,
    compare_retrieval,
    render_retrieval,
    settings_text,
)

from support_agent_evals.agent import SearchPolicyArguments
from support_agent_evals.faults import NO_FAULTS, ActiveFaults
from support_agent_evals.gateway import (
    EMBEDDING_MODEL,
    MissingRecording,
    ModelUnreachable,
    NotRun,
    OllamaGateway,
    RecordingStopped,
)
from support_agent_evals.golden import Case, load_cases, load_held_out
from support_agent_evals.policy_search import (
    CURRENT_SETTINGS,
    SearchSettings,
    embedded_passages,
    index_policies,
    search_policy,
)
from support_agent_evals.retrieval_scoring import score, to_search
from support_agent_evals.store import Connection, connect

ROOT = Path(__file__).parents[1]
BASELINE = ROOT / "results" / "retrieval_baseline.json"
REPORT = ROOT / "docs" / "retrieval.md"
EXPERIMENTS = ROOT / "docs" / "retrieval-experiments.md"

# Beside the recordings of the cases, which hold the embeddings of the agent's own queries.
CUSTOMER = "retrieval/customer"
PASSAGES = "retrieval/experiments"


def scored_cases() -> list[Case]:
    return [case for case in load_cases() if case.expected_citations]


def public_documents() -> set[str]:
    world = load_world()
    return {document_id for document_id in world.documents if world.is_public(document_id)}


def agent_queries(case: Case, recorded: Recorded) -> list[str]:
    """The queries of the searches that the recorded model asked for."""
    path = recorded.folder / f"{case.id}.jsonl"
    if not path.exists():
        raise MissingRecording(f"no recording in {path.name}")
    _, recordings = recorded.gateway(case.id)
    queries = []
    for call in recordings.tool_calls("search_policy"):
        try:
            queries.append(SearchPolicyArguments.model_validate(call.arguments).query)
        except ValidationError:
            continue  # The tool refused it, so there was no search.
    return queries


def retrieve(
    conn: Connection,
    cases: Sequence[Case],
    recorded: Recorded,
    *,
    faults: ActiveFaults = NO_FAULTS,
    settings: SearchSettings = CURRENT_SETTINGS,
) -> dict[str, CaseRetrieval]:
    """Run every query of the cases through the real search. The passages must be indexed."""
    public = public_documents()
    customer, _ = recorded.gateway(CUSTOMER)
    results: dict[str, CaseRetrieval] = {}
    for case in cases:
        results[case.id] = {}
        for kind in ("customer", "agent"):
            gateway = customer if kind == "customer" else recorded.gateway(case.id)[0]
            try:
                queries = case.turns if kind == "customer" else agent_queries(case, recorded)
                searches = [
                    to_search(
                        query,
                        search_policy(conn, gateway, query, faults=faults, settings=settings),
                    )
                    for query in queries
                ]
            except NotRun as error:
                results[case.id][kind] = Retrieved(problem=str(error))
                continue
            results[case.id][kind] = Retrieved(
                searches=searches,
                score=score(searches, case.expected_citations, public) if searches else None,
            )
    return results


def index(
    conn: Connection, recorded: Recorded, settings: SearchSettings = CURRENT_SETTINGS
) -> None:
    """Store the passages. The agent's own passages are recorded with its cases."""
    same = (settings.split, settings.title) == (CURRENT_SETTINGS.split, CURRENT_SETTINGS.title)
    index_policies(conn, recorded.gateway("policies" if same else PASSAGES)[0], settings)


def check(faults: ActiveFaults = NO_FAULTS) -> int:
    """Replay and compare. Never writes the baseline and never calls a model."""
    if not BASELINE.exists():
        print(f"FAILED: there is no baseline at {BASELINE}")
        return 1
    baseline = RetrievalResults.model_validate_json(BASELINE.read_text(encoding="utf-8"))
    cases, recorded = scored_cases(), Recorded(RECORDINGS)
    try:
        with connect() as conn:
            reset(conn)
            index(conn, recorded)
            now = retrieve(conn, cases, recorded, faults=faults)
    except NotRun as error:
        print(f"FAILED: the policies cannot be indexed: {error}")
        return 1
    needs = {case.id: case.expected_citations for case in cases}
    comparison = compare_retrieval(baseline.cases, now, needs)
    if baseline.settings != settings_text(CURRENT_SETTINGS):
        comparison.blocking.append("the search settings are not those of the baseline")
    if baseline.models != embedding_model(recorded):
        comparison.blocking.append("the embedding model is not the one of the baseline")
    # With a case missing, the report cannot be made. That is already blocking.
    if baseline.cases.keys() == needs.keys() and report_of(baseline) != _read(REPORT):
        comparison.blocking.append(
            f"{REPORT.name} does not fit {BASELINE.name} and the baseline of evals.py"
        )
    for name, lines in (
        ("Known misses, not blocking", comparison.known),
        ("Better than the baseline, not blocking", comparison.fixed),
        ("BLOCKING", comparison.blocking),
    ):
        print(f"{name}: {len(lines)}")
        for line in lines:
            print(f"  {line}")
    print(f"{'FAILED' if comparison.blocking else 'passed'}: retrieval of {len(cases)} cases")
    return int(bool(comparison.blocking))


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def embedding_model(recorded: Recorded) -> dict[str, str]:
    return {name: d for name, d in recorded.models().items() if name == EMBEDDING_MODEL}


def report_of(results: RetrievalResults) -> str:
    graded = load_baseline()
    if graded is None:
        raise SetupError("write the baseline of evals.py first")
    return render_retrieval(results, graded, load_cases(), set(load_held_out()))


def _problems(results: Mapping[str, CaseRetrieval]) -> list[str]:
    return [
        f"{case_id}, {kind}: {retrieved.problem}"
        for case_id, kinds in results.items()
        for kind, retrieved in kinds.items()
        if retrieved.problem
    ]


def write_baseline() -> int:
    # Imported here, because Ragas is slow to import and the check does not need it.
    from ragas_scores import ragas_score

    cases, recorded = scored_cases(), Recorded(RECORDINGS)
    with connect() as conn:
        reset(conn)
        index(conn, recorded)
        found = retrieve(conn, cases, recorded)
    if problems := _problems(found):
        print("not written:", *problems, sep="\n  ")
        return 1
    for case in cases:
        for retrieved in found[case.id].values():
            if retrieved.searches:
                retrieved.ragas = ragas_score(retrieved.searches, case.expected_citations)
    results = RetrievalResults(
        date=dt.date.today(),
        models=embedding_model(recorded),
        settings=settings_text(CURRENT_SETTINGS),
        cases=found,
    )
    BASELINE.write_text(results.to_json(), encoding="utf-8", newline="\n")
    REPORT.write_text(report_of(results), encoding="utf-8", newline="\n")
    print(f"wrote {BASELINE}\nwrote {REPORT}")
    return 0


def experiments() -> int:
    """Compare on the development cases, choose by the rule in ADR 0005, then show held-out."""
    held_out, recorded = set(load_held_out()), Recorded(RECORDINGS)
    development = [case for case in scored_cases() if case.id not in held_out]
    with connect() as conn:
        reset(conn)

        def run(name: str, cases: Sequence[Case]) -> dict[str, CaseRetrieval]:
            index(conn, recorded, SETTINGS[name])
            return retrieve(conn, cases, recorded, settings=SETTINGS[name])

        found = {name: run(name, development) for name in SETTINGS}
        if problems := [p for results in found.values() for p in _problems(results)]:
            print("not written:", *problems, sep="\n  ")
            return 1
        chosen = choose_setting(found)
        rest = [case for case in scored_cases() if case.id in held_out]
        final = {name: run(name, rest) for name in dict.fromkeys(["current", chosen])}
    text = render_experiments(dt.date.today(), found, chosen, final)
    EXPERIMENTS.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {EXPERIMENTS}\nchosen: {chosen}")
    return 0


def record(live: OllamaGateway | None = None) -> int:
    """Only embeddings: the customers' messages, and the passages of the other settings."""
    live = live or OllamaGateway()
    try:
        save_models(RECORDINGS, live)
        recorded = Recorded(RECORDINGS, live)
        customer, messages = recorded.gateway(CUSTOMER)
        for case in scored_cases():
            for turn in case.turns:
                customer.embed_query(turn)
        messages.drop_unused()
        gateway, passages = recorded.gateway(PASSAGES)
        for split, title in {(s.split, s.title) for s in SETTINGS.values()}:
            if (split, title) != (CURRENT_SETTINGS.split, CURRENT_SETTINGS.title):
                gateway.embed_passages(embedded_passages(SearchSettings(split=split, title=title)))
        passages.drop_unused()
    except (ModelUnreachable, RecordingStopped) as error:
        print(f"stopped: {error}\nStart Ollama and run the same command to continue.")
        return 1
    print(f"{customer.live_calls + gateway.live_calls} live embedding calls")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = {
        "check": check,
        "baseline": write_baseline,
        "experiments": experiments,
        "record": record,
    }
    parser.add_argument("command", choices=commands)
    command = parser.parse_args().command
    try:
        sys.exit(commands[command]())
    except SetupError as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
