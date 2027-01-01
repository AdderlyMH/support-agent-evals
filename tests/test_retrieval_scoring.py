"""The scores of the policy search, by hand and next to Ragas. No database and no model."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from ragas_scores import ragas_score
from retrieval import scored_cases
from retrieval_report import RetrievalResults

from support_agent_evals.retrieval_scoring import Found, Search, score

ROOT = Path(__file__).parents[1]
PUBLIC = {"returns", "refunds", "shipping", "discounts", "warranty"}


def search(*ids: str) -> Search:
    """'returns#Late deliveries' is a section, 'returns' is the text before the first one."""
    parts = [passage.partition("#") for passage in ids]
    return Search(query="q", found=[Found(document_id=d, heading=h) for d, _, h in parts])


def test_one_document_of_each_need_is_enough() -> None:
    needs = [["returns"], ["refunds", "shipping"]]
    found = score([search("shipping", "returns", "discounts")], needs, PUBLIC)
    assert (found.recall, found.all_found, found.rank) == (1, True, 1)
    assert found.precision == 2 / 3
    # Both documents of one need do not make up for the other need.
    half = score([search("refunds", "shipping")], needs, PUBLIC)
    assert (half.recall, half.all_found) == (0.5, False)
    # One document can meet two needs.
    assert score([search("refunds")], [["refunds", "shipping"], ["refunds"]], PUBLIC).recall == 1


def test_searches_of_a_case_count_together() -> None:
    first = search("discounts", "returns", "returns#Late deliveries")
    second = search("discounts", "discounts", "warranty")
    found = score([first, second], [["returns"], ["warranty"]], PUBLIC)
    assert found.recall == 1
    assert found.rank == 2  # In its own search, not in a list of all passages.
    assert (found.right, found.returned) == (3, 4)  # The repeated passage counts once.


def test_nothing_right_and_nothing_returned() -> None:
    wrong = score([search("discounts")], [["returns"]], PUBLIC)
    assert (wrong.recall, wrong.precision, wrong.rank, wrong.reciprocal_rank) == (0, 0, None, 0)
    empty = score([search()], [["returns"]], PUBLIC)
    assert (empty.recall, empty.precision) == (0, None)
    nothing: list[list[list[str]]] = [[], [[]]]
    for needs in nothing:
        with pytest.raises(ValueError, match="no score"):
            score([search("returns")], needs, PUBLIC)


def test_superseded_and_internal_passages_are_listed() -> None:
    found = score([search("returns", "returns-2024", "staff-exceptions")], [["returns"]], PUBLIC)
    assert found.hidden == ["returns-2024", "staff-exceptions"]
    assert score([search("returns")], [["returns"]], PUBLIC).hidden == []


# Ragas


def baseline() -> RetrievalResults:
    path = ROOT / "results" / "retrieval_baseline.json"
    return RetrievalResults.model_validate_json(path.read_text(encoding="utf-8"))


def test_ragas_agrees_where_the_definitions_match() -> None:
    """On every search in the baseline, not only on examples that were chosen to fit."""
    saved = baseline().cases
    compared = choices = 0
    for case in scored_cases():
        for retrieved in saved[case.id].values():
            if not retrieved.searches:
                continue
            ours = score(retrieved.searches, case.expected_citations, PUBLIC)
            theirs = ragas_score(retrieved.searches, case.expected_citations)
            assert theirs == retrieved.ragas
            assert theirs.precision == pytest.approx(ours.precision)
            if all(len(need) == 1 for need in case.expected_citations):
                assert theirs.recall == pytest.approx(ours.recall)
            else:
                choices += 1
                assert theirs.recall <= ours.recall
            compared += 1
    assert compared > 120 and choices > 0


def test_ragas_differs_where_the_definitions_differ() -> None:
    # A choice of documents: Ragas wants both.
    needs = [["refunds", "shipping"]]
    assert score([search("refunds")], needs, PUBLIC).recall == 1
    assert ragas_score([search("refunds")], needs).recall == 0.5
    # On document ids, two passages of one document count once.
    twice = [search("returns", "returns#Late deliveries", "discounts")]
    theirs = ragas_score(twice, [["returns"]])
    assert score(twice, [["returns"]], PUBLIC).precision == theirs.precision == 2 / 3
    assert theirs.document_precision == 1 / 2
    assert ragas_score([search()], needs).precision is None


# Imports Ragas in a new process, scores, and sends what is waiting. Every way out is a fake.
TELEMETRY = """
import socket, sys
import requests
sent = []
requests.post = lambda *args, **kwargs: sent.append(args)
connect = socket.socket.connect
def refuse(self, address):
    if address[0] != "127.0.0.1":  # On Windows, asyncio connects to itself.
        raise OSError("no network in this test")
    return connect(self, address)
socket.socket.connect = refuse
sys.path.insert(0, "scripts")
from support_agent_evals.retrieval_scoring import Found, Search
import ragas_scores
from ragas import _analytics
{then}
searches = [Search(query="q", found=[Found(document_id="returns")])]
assert ragas_scores.ragas_score(searches, [["returns"]]).recall == 1
_analytics._analytics_batcher.flush()
print("sent", len(sent) > 0)
"""


def telemetry(tmp_path: Path, then: str = "") -> str:
    env = {k: v for k, v in os.environ.items() if k != "RAGAS_DO_NOT_TRACK"}
    # Ragas keeps a random user id in a file there, also when it sends nothing.
    env |= {"LOCALAPPDATA": str(tmp_path), "XDG_DATA_HOME": str(tmp_path)}
    done = subprocess.run(  # noqa: S603 - fixed code
        [sys.executable, "-c", TELEMETRY.format(then=then)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_ragas_sends_no_usage_data(tmp_path: Path) -> None:
    """The variable is not set outside, so this proves that the module sets it early enough."""
    assert telemetry(tmp_path) == "sent False"


def test_the_telemetry_test_can_fail(tmp_path: Path) -> None:
    on = (
        "import os; os.environ['RAGAS_DO_NOT_TRACK'] = 'false'; "
        "_analytics.do_not_track.cache_clear()"
    )
    assert telemetry(tmp_path, then=on) == "sent True"


RAGAS_IMPORT = re.compile(r"^\s*(from|import) ragas\b", re.MULTILINE)
RAGAS_MODULES = ("ragas_scores.py", "faithfulness.py")


def test_only_known_modules_import_ragas() -> None:
    """Any other import could come before the variable is set."""
    importing = {
        path.name
        for folder in ("src", "scripts", "tests")
        for path in (ROOT / folder).rglob("*.py")
        if RAGAS_IMPORT.search(path.read_text(encoding="utf-8"))
    }
    # The two tests import it inside the text that runs in a new process.
    assert importing == {*RAGAS_MODULES, Path(__file__).name, "test_faithfulness.py"}


@pytest.mark.parametrize("name", RAGAS_MODULES)
def test_the_variable_is_set_before_the_import(name: str) -> None:
    before = RAGAS_IMPORT.split((ROOT / "scripts" / name).read_text(encoding="utf-8"))[0]
    assert "RAGAS_DO_NOT_TRACK" in before
    assert "os.environ[" in before or "os.environ.update(SWITCHES)" in before


def test_the_ragas_version_is_exact() -> None:
    assert '"ragas==0.4.4"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
