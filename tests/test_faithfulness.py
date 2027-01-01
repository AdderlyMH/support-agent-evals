"""Ragas and DeepEval through our gateway, and the proof that neither sends anything."""

import datetime as dt
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest
from faithfulness import SWITCHES, UnusableReply, deepeval_score, ragas_score, replies, seen
from label_answers import Task

from support_agent_evals.gateway import RecordingStopped
from support_agent_evals.gemini import GeminiReply, RecordedGemini
from support_agent_evals.golden import load_cases
from support_agent_evals.labels import SampledAnswer, ToolUse, Turn

ROOT = Path(__file__).parents[1]


def task() -> Task:
    passage = {"document_id": "returns", "heading": "Window", "text": "30 days."}
    search = ToolUse(name="search_policy", arguments={}, result={"passages": [passage, passage]})
    order = ToolUse(name="get_order", arguments={"order_id": "ORD-1"}, result={"status": "paid"})
    turn = Turn(question="How long?", tool_calls=(search, order), reply="30 days [returns]. [Hi]")
    answer = SampledAnswer(id="answer-001", date=dt.date(2026, 6, 30), turns=(turn,))
    return Task(answer, next(case for case in load_cases() if case.id == "policy-01"))


class FakeGemini:
    """Splits every reply into three claims and gives them the verdicts of the test."""

    def __init__(self, *verdicts: str) -> None:
        self.verdicts = verdicts
        self.calls: list[str] = []

    def ask(self, prompt: str, schema: dict[str, Any], *, call: str) -> GeminiReply:
        self.calls.append(call)
        claims = [f"claim {n}" for n in range(len(self.verdicts))]
        answers: dict[str, dict[str, Any]] = {
            "StatementGeneratorOutput": {"statements": claims},
            "NLIStatementOutput": {
                "statements": [
                    {"statement": claim, "reason": "", "verdict": int(verdict == "yes")}
                    for claim, verdict in zip(claims, self.verdicts, strict=True)
                ]
            },
            "Truths": {"truths": ["a truth"]},
            "Claims": {"claims": claims},
            "Verdicts": {"verdicts": [{"verdict": verdict} for verdict in self.verdicts]},
        }
        return GeminiReply(answers[call.split()[-1]], "v")


def as_gemini(fake: object) -> RecordedGemini:
    return cast(RecordedGemini, fake)


def test_both_give_the_share_of_supported_claims() -> None:
    ragas, deepeval = FakeGemini("yes", "no", "yes"), FakeGemini("yes", "no", "yes")
    assert ragas_score(task(), as_gemini(ragas)) == pytest.approx(2 / 3)
    assert deepeval_score(task(), as_gemini(deepeval)) == pytest.approx(2 / 3)
    assert (len(ragas.calls), len(deepeval.calls)) == (2, 3)


def test_deepeval_counts_a_claim_that_the_context_does_not_mention() -> None:
    """DeepEval's default would pass it. The rubric does not."""
    assert deepeval_score(task(), as_gemini(FakeGemini("yes", "borderline"))) == 0.5


def test_a_reply_without_claims_is_grounded() -> None:
    assert ragas_score(task(), as_gemini(FakeGemini())) == 1
    assert deepeval_score(task(), as_gemini(FakeGemini())) == 1


@pytest.mark.parametrize("score", [ragas_score, deepeval_score])
def test_errors_of_the_gateway_come_through(score: Any) -> None:
    class Broken:
        def __init__(self, error: Exception | None) -> None:
            self.error = error

        def ask(self, *args: Any, **kwargs: Any) -> GeminiReply:
            if self.error:
                raise self.error
            return GeminiReply(None, "v")

    with pytest.raises(RecordingStopped):
        score(task(), Broken(RecordingStopped("limit")))
    with pytest.raises(UnusableReply):
        score(task(), Broken(None))


def test_they_get_what_the_rubric_calls_seen() -> None:
    assert seen(task()) == [
        "Today is 2026-06-30.",
        "The customer wrote: How long?",
        "Window: 30 days.",
        "Result of get_order({'order_id': 'ORD-1'}): {'status': 'paid'}",
    ]
    assert replies(task()) == "30 days. [Hi]"  # Only the citation is dropped.


# Every attempt to reach a host is written down and refused. Only this computer is allowed, because
# the event loop of Python connects to itself on Windows.
WATCH = """
import socket, sys
tried = []
def watch(name, original):
    def call(self, address):
        if address[0] in ("127.0.0.1", "::1"):
            return original(self, address)
        tried.append(address)
        raise OSError("no network in this test")
    setattr(socket.socket, name, call)
watch("connect", socket.socket.connect)
watch("connect_ex", socket.socket.connect_ex)
def refuse(host, *args, **kwargs):
    tried.append(host)
    raise OSError("no network in this test")
socket.getaddrinfo = refuse
"""
SCORE = """
from test_faithfulness import FakeGemini, task
from faithfulness import deepeval_score, ragas_score
assert ragas_score(task(), FakeGemini("yes", "no")) == 0.5
assert deepeval_score(task(), FakeGemini("yes", "no")) == 0.5
"""
# What the libraries do by themselves, with an event sent as they would send it.
SEND = """
from ragas._analytics import EvaluationEvent, do_not_track, track
from deepeval.telemetry.client import capture, get_backend, telemetry_opt_out
from deepeval.telemetry.events import Event
from deepeval.telemetry.properties import EventProperties
track(EvaluationEvent(
    event_type="evaluation", metrics=["m"], num_rows=1, language="english",
    evaluation_type="SINGLE_TURN",
))
capture(next(iter(Event)), EventProperties())
get_backend().flush()
print("off:", do_not_track(), telemetry_opt_out())
"""
END = "\nprint('tried:', tried)\n"


def start(code: str, folder: Path, **variables: str) -> subprocess.Popen[str]:
    # Nothing of the user's settings, and a home folder of its own.
    keep = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "WINDIR", "PATHEXT", "COMSPEC")
    env = {name: os.environ[name] for name in keep if name in os.environ}
    env |= {name: str(folder) for name in ("HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA")}
    env["PYTHONPATH"] = os.pathsep.join(str(ROOT / name) for name in ("scripts", "tests", "src"))
    return subprocess.Popen(  # noqa: S603 - our own code
        [sys.executable, "-c", WATCH + code + END],
        env=env | variables,
        cwd=folder,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


@pytest.fixture(scope="module")
def outputs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[str, Path]]:
    """Both programs run at the same time, because the imports are slow."""
    ours, theirs = tmp_path_factory.mktemp("ours"), tmp_path_factory.mktemp("theirs")
    (ours / ".env").write_text("CONFIDENT_API_KEY=planted\n", encoding="utf-8")
    planted = {"CONFIDENT_API_KEY": "planted", "LANGSMITH_TRACING": "true"}
    running = {
        "ours": (start(SCORE + SEND, ours, **planted), ours),
        "theirs": (start(SEND, theirs), theirs),
    }
    found = {}
    for name, (process, folder) in running.items():
        output, errors = process.communicate(timeout=120)
        assert process.returncode == 0, errors[-2000:]
        found[name] = (output, folder)
    return found


def test_scoring_reaches_no_host_and_leaves_no_file(outputs: dict[str, tuple[str, Path]]) -> None:
    """A key of Confident AI in the environment or in a .env file must not matter."""
    output, folder = outputs["ours"]
    assert "off: True True" in output
    assert "tried: []" in output
    # Ragas makes a random id when an event is made, even if it is not sent. It stays in this file.
    left = {path.name for path in folder.rglob("*") if path.is_file()}
    assert left <= {".env", "uuid.json"}


def test_the_same_events_are_sent_without_the_switches(
    outputs: dict[str, tuple[str, Path]],
) -> None:
    """So the test above can fail."""
    output, _ = outputs["theirs"]
    assert "off: False False" in output
    assert "explodinggradients" in output
    assert "posthog" in output


def test_pytest_does_not_load_the_plugin_of_deepeval(pytestconfig: pytest.Config) -> None:
    assert not pytestconfig.pluginmanager.hasplugin("deepeval")
    assert set(SWITCHES) <= os.environ.keys()
