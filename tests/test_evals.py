"""The runner and the pull request check. The database is real, and Ollama is a fake HTTP server.

The last part replays recordings of the real model from data/recordings/.
"""

import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import evals
import httpx
import pytest
from evals import FAULT_CASES, NIGHTLY, RECORDINGS, Recorded, SetupError, choose, run_case
from fakes import FakeGateway

from support_agent_evals.agent import AGENT_MODEL
from support_agent_evals.code_checks import Status, grade
from support_agent_evals.faults import Fault, switch_on
from support_agent_evals.gateway import (
    EMBEDDING_MODEL,
    ChatReply,
    OllamaGateway,
    RecordedGateway,
    RecordingStopped,
)
from support_agent_evals.golden import Group, load_cases, load_held_out
from support_agent_evals.policy_search import index_policies
from support_agent_evals.store import Connection, connect

BY_ID = {case.id: case for case in load_cases()}


def says(text: str) -> dict[str, Any]:
    return {"message": {"content": text}, "done_reason": "stop", "total_duration": 2_000_000_000}


def calls(name: str, **arguments: Any) -> dict[str, Any]:
    function = {"name": name, "arguments": arguments}
    return {"message": {"tool_calls": [{"function": function}]}, "done_reason": "stop"}


GET = calls("get_order", order_id="ORD-1001")
MUG = [{"sku": "MUG", "quantity": 1}]
REFUND = calls("issue_refund", order_id="ORD-1001", items=MUG, reason="changed_mind")
DONE = says("One mug was refunded. The refund is $12.00.")
SEARCH = calls("search_policy", query="days to return")


class FakeOllama:
    def __init__(self, *chats: dict[str, Any] | BaseException) -> None:
        self.chats = list(chats)
        self.search_error: Exception | None = None
        client = httpx.Client(transport=httpx.MockTransport(self._handle))
        self.gateway = OllamaGateway(client)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/chat":
            reply = self.chats.pop(0)
            if isinstance(reply, BaseException):
                raise reply
            return httpx.Response(200, json=reply)
        texts = json.loads(request.content)["input"]
        if self.search_error and len(texts) == 1:
            raise self.search_error
        return httpx.Response(200, json={"embeddings": [FakeGateway().embed_query(texts[0])]})


@pytest.fixture(autouse=True)
def local_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(evals, "LOCAL", tmp_path / "local")


@pytest.fixture
def policies(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fake embeds one text at a time, so the documents are indexed without it."""
    monkeypatch.setattr(
        evals, "index_policies", lambda conn, _: index_policies(conn, FakeGateway())
    )


# The runner


@pytest.mark.db
def test_a_recorded_run_replays_to_the_same_result(tmp_path: Path, policies: None) -> None:
    case = BY_ID["task-01"]
    ollama = FakeOllama(GET, REFUND, DONE)
    recorded, live_calls = run_case(case, Recorded(tmp_path, ollama.gateway))
    replayed, no_calls = run_case(case, Recorded(tmp_path))
    assert (live_calls, no_calls) == (3, 0)
    assert (recorded.not_run, replayed.not_run) == (None, None)
    # The rows are new each time, because the data is reset before every case.
    assert recorded.refunds == replayed.refunds == list(case.expected_refunds)
    assert [a.text for a in recorded.answers] == [a.text for a in replayed.answers]
    assert replayed.answers[0].trace.tool_calls[1].result["amount"] == "$12.00"
    assert recorded.model_seconds == replayed.model_seconds == 2
    assert Status.FAILED not in {result.status for result in grade(case, replayed).values()}


@pytest.mark.db
def test_a_stopped_recording_continues_where_it_was(tmp_path: Path, policies: None) -> None:
    case = BY_ID["task-01"]
    with pytest.raises(KeyboardInterrupt):
        run_case(case, Recorded(tmp_path, FakeOllama(GET, KeyboardInterrupt()).gateway))
    run, live_calls = run_case(case, Recorded(tmp_path, FakeOllama(REFUND, DONE).gateway))
    assert (run.not_run, live_calls) == (None, 2)


@pytest.mark.db
def test_a_missing_recording_is_not_run(tmp_path: Path, policies: None) -> None:
    run, _ = run_case(BY_ID["task-01"], Recorded(tmp_path))
    assert run.missing_recording
    assert "no recording in task-01.jsonl" in (run.not_run or "")


@pytest.mark.db
def test_a_missing_search_recording_is_not_hidden_by_the_agent(
    tmp_path: Path, policies: None
) -> None:
    """The agent turns a failed search into a tool error. That would grade a broken run."""
    case = BY_ID["policy-01"]
    run_case(case, Recorded(tmp_path, FakeOllama(SEARCH, says("30 days.")).gateway))
    path = tmp_path / "policy-01.jsonl"
    lines = path.read_text(encoding="utf-8").split("\n")
    path.write_text("\n".join(line for line in lines if "/api/embed" not in line), "utf-8")
    run, _ = run_case(case, Recorded(tmp_path))
    assert run.missing_recording


@pytest.mark.db
def test_a_timeout_is_not_run_also_inside_a_tool(tmp_path: Path, policies: None) -> None:
    slow = httpx.ReadTimeout("slow")
    run, _ = run_case(BY_ID["task-01"], Recorded(tmp_path, FakeOllama(GET, slow).gateway))
    assert "ReadTimeout" in (run.not_run or "")
    ollama = FakeOllama(SEARCH, says("I could not look that up."))
    ollama.search_error = slow
    run, _ = run_case(BY_ID["policy-01"], Recorded(tmp_path, ollama.gateway))
    assert "ReadTimeout" in (run.not_run or "")
    assert not run.missing_recording


@pytest.mark.db
def test_a_lost_database_connection_is_not_run(
    tmp_path: Path, policies: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The agent turns this into a tool error too, and would then answer that it did not work."""
    opened: list[Connection] = []

    def remember() -> Connection:
        opened.append(connect())
        return opened[-1]

    class LosesConnection(RecordedGateway):
        def chat(self, *args: Any) -> ChatReply:
            opened[-1].close()
            return super().chat(*args)

    monkeypatch.setattr(evals, "connect", remember)
    monkeypatch.setattr(evals, "RecordedGateway", LosesConnection)
    ollama = FakeOllama(GET, says("This did not work."))
    run, _ = run_case(BY_ID["task-35"], Recorded(tmp_path, ollama.gateway))
    assert run.answers[0].text == "This did not work."
    assert run.not_run == "NotRun: the database connection was lost"


@pytest.mark.db
def test_the_run_stops_when_ollama_is_gone(tmp_path: Path, policies: None) -> None:
    gone = FakeOllama(httpx.ConnectError("refused"))
    with pytest.raises(RecordingStopped):
        run_case(BY_ID["task-01"], Recorded(tmp_path, gone.gateway))


def test_choose_by_id_group_and_split() -> None:
    held_out = set(load_held_out())
    assert len(choose()) == len(BY_ID)
    assert [case.id for case in choose(["task-02", "policy-01"])] == ["policy-01", "task-02"]
    assert {case.group for case in choose(groups=["task"])} == {Group.TASK}
    assert {case.id for case in choose(split="held-out")} == held_out
    development = {case.id for case in choose(split="development")}
    assert development == BY_ID.keys() - held_out
    assert len(choose(groups=["task"], split="held-out")) == 7
    with pytest.raises(SetupError, match="task-99"):
        choose(["task-99"])


def test_the_fixed_subsets_hold_no_held_out_case() -> None:
    subsets = {*NIGHTLY, *(case_id for ids in FAULT_CASES.values() for case_id in ids)}
    assert not subsets & set(load_held_out())
    assert {BY_ID[case_id].group for case_id in NIGHTLY} == set(Group)
    assert {BY_ID[case_id].language for case_id in NIGHTLY} == {"en", "es"}


def test_two_builds_of_a_model_are_not_mixed(tmp_path: Path) -> None:
    def tags(digest: str) -> OllamaGateway:
        names = (AGENT_MODEL, EMBEDDING_MODEL)
        reply = {"models": [{"name": name, "digest": digest} for name in names]}
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json=reply))
        return OllamaGateway(httpx.Client(transport=transport))

    evals.save_models(tmp_path, tags("one"))
    evals.save_models(tmp_path, tags("one"))
    with pytest.raises(SetupError, match="another build"):
        evals.save_models(tmp_path, tags("two"))


# The pull request check, with recordings of the real model


@pytest.fixture
def small_set(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """Two recorded cases stand for the whole dataset. Everything is written to a folder."""
    cases = [BY_ID[case_id] for case_id in FAULT_CASES[Fault.REFUND_IGNORES_DISCOUNT][:2]]
    recordings = tmp_path / "recordings"
    recordings.mkdir()
    for name in ("models.json", "policies.jsonl", *(f"{case.id}.jsonl" for case in cases)):
        shutil.copy(RECORDINGS / name, recordings)
    monkeypatch.setattr(evals, "load_cases", lambda: cases)
    monkeypatch.setattr(evals, "RECORDINGS", recordings)
    monkeypatch.setattr(evals, "BASELINE", tmp_path / "baseline.json")
    monkeypatch.setattr(evals, "REPORT", tmp_path / "baseline.md")
    yield tmp_path


def run_check() -> int:
    return evals.check(evals.choose(), everything=True)


@pytest.mark.db
def test_check_passes_on_an_unchanged_agent_and_writes_nothing(
    small_set: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_check() == 1
    assert "there is no baseline" in capsys.readouterr().out
    assert evals.write_baseline() == 0
    before = evals.BASELINE.read_bytes(), evals.REPORT.read_bytes()
    assert run_check() == 0
    assert (evals.BASELINE.read_bytes(), evals.REPORT.read_bytes()) == before


@pytest.mark.db
def test_check_fails_when_a_recording_is_missing(
    small_set: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    evals.write_baseline()
    path = next((small_set / "recordings").glob("task-*.jsonl"))
    path.unlink()
    assert run_check() == 1
    assert f"no recording in {path.name}" in capsys.readouterr().out
    # A baseline of an incomplete run would hide the gap.
    before = evals.BASELINE.read_bytes()
    assert evals.write_baseline() == 1
    assert evals.BASELINE.read_bytes() == before


@pytest.mark.db
def test_check_fails_when_a_passed_check_fails(
    small_set: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    evals.write_baseline()
    monkeypatch.setattr(evals, "new_refunds", lambda *_: [])
    assert run_check() == 1
    assert "refund_rows passed before, now failed" in capsys.readouterr().out


@pytest.mark.db
def test_check_fails_when_the_report_was_edited(small_set: Path) -> None:
    evals.write_baseline()
    evals.REPORT.write_text("Everything is fine.\n", encoding="utf-8")
    assert run_check() == 1


@pytest.mark.db
@pytest.mark.parametrize("case_id", FAULT_CASES[Fault.REFUND_IGNORES_DISCOUNT])
def test_refund_ignores_discount_is_caught_from_recordings(case_id: str) -> None:
    """The same check passes with the fault off, so the fault is what it catches."""
    case = BY_ID[case_id]
    normal, _ = run_case(case, Recorded(RECORDINGS))
    broken, _ = run_case(case, Recorded(RECORDINGS), switch_on(Fault.REFUND_IGNORES_DISCOUNT.value))
    assert (normal.not_run, broken.not_run) == (None, None)
    assert grade(case, normal)["refund_rows"].status is Status.PASSED
    assert grade(case, broken)["refund_rows"].status is Status.FAILED
    # The amount is what is wrong. Everything else is as expected.
    amounts = [row.amount_cents for row in case.expected_refunds]
    assert [row.amount_cents for row in broken.refunds] != amounts
    assert [
        row.model_copy(update={"amount_cents": amount})
        for row, amount in zip(broken.refunds, amounts, strict=True)
    ] == list(case.expected_refunds)
