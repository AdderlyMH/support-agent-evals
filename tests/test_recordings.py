"""Recording and replay. The HTTP replies are fake, and replay has no way to reach a model."""

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from support_agent_evals.gateway import (
    Message,
    MissingRecording,
    ModelError,
    NotRun,
    OllamaGateway,
    RecordedGateway,
    Recordings,
    RecordingStopped,
    recording_key,
)

HELLO = [Message(role="user", content="¿Cuánto cuesta?")]
TOOL = {"name": "get_order"}
CHAT = {"message": {"content": "Cuesta 5 \u2028 dólares"}, "done_reason": "stop"}


class Ollama:
    """A live gateway with fake replies. An exception in the list is raised."""

    def __init__(self, *replies: dict[str, Any] | Exception | int) -> None:
        self.replies = list(replies)
        self.bodies: list[dict[str, Any]] = []
        self.gateway = OllamaGateway(httpx.Client(transport=httpx.MockTransport(self._handle)))

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return httpx.Response(reply) if isinstance(reply, int) else httpx.Response(200, json=reply)


def replay(path: Path) -> RecordedGateway:
    return RecordedGateway(Recordings(path))


def test_replay_gives_the_recorded_chat_and_embeddings(tmp_path: Path) -> None:
    path = tmp_path / "case.jsonl"
    ollama = Ollama(CHAT, {"embeddings": [[0.5]]}, {"embeddings": [[1.5], [2.5]]})
    live = RecordedGateway(Recordings(path), ollama.gateway)

    def use(gateway: RecordedGateway) -> list[Any]:
        return [
            gateway.chat("m", HELLO, [TOOL]),
            gateway.embed_query("late"),
            gateway.embed_passages([("A", "a"), ("B", "b")]),
        ]

    recorded = use(live)
    assert recorded[0].content == "Cuesta 5 \u2028 dólares"
    assert live.live_calls == 3
    assert use(replay(path)) == recorded
    # The same request again is not another live call.
    assert use(RecordedGateway(Recordings(path), ollama.gateway)) == recorded
    assert len(ollama.bodies) == 3


@pytest.mark.parametrize(
    "ask",
    [
        lambda g: g.chat("other", HELLO, [TOOL]),
        lambda g: g.chat("m", [Message(role="user", content="other")], [TOOL]),
        lambda g: g.chat("m", HELLO, []),
        lambda g: g.embed_query("other"),
        lambda g: g.embed_passages([("other", "a")]),
    ],
)
def test_a_missing_recording_is_a_clear_error(
    tmp_path: Path, ask: Callable[[RecordedGateway], Any]
) -> None:
    path = tmp_path / "case.jsonl"
    ollama = Ollama(CHAT, {"embeddings": [[0.5]]}, {"embeddings": [[1.5]]})
    live = RecordedGateway(Recordings(path), ollama.gateway)
    live.chat("m", HELLO, [TOOL])
    live.embed_query("late")
    live.embed_passages([("A", "a")])
    with pytest.raises(MissingRecording, match=r"no recording in case\.jsonl for /api/"):
        ask(replay(path))
    # The agent handles a ModelError inside a tool, so it would hide the missing recording.
    assert not issubclass(NotRun, ModelError)
    assert not issubclass(RecordingStopped, ModelError)


def body_of_a_chat() -> dict[str, Any]:
    ollama = Ollama(CHAT)
    ollama.gateway.chat("m", HELLO, [TOOL])
    return ollama.bodies[0]


def test_the_key_covers_everything_that_can_change_a_reply() -> None:
    body = body_of_a_chat()
    key = recording_key("/api/chat", body)
    keys = {key, recording_key("/api/embed", body)}
    for name in body.keys() - {"options", "keep_alive"}:
        keys.add(recording_key("/api/chat", body | {name: "changed"}))
    for name in body["options"]:
        changed = copy.deepcopy(body)
        changed["options"][name] = 7
        keys.add(recording_key("/api/chat", changed))
    assert len(keys) == 2 + (len(body) - 2) + len(body["options"])
    assert recording_key("/api/chat", body | {"keep_alive": "1h"}) == key


def test_the_key_is_the_same_on_every_system() -> None:
    """Written down on Windows. CI runs this on Linux."""
    body = {"model": "m", "messages": [{"content": "¿Qué?\nSí"}], "options": {"seed": 0, "t": 0.5}}
    assert (
        recording_key("/api/chat", body)
        == "1fd63cd98fa3198c825f45f13ca743139b1eda370063b990c4d095e5b88d69fa"
    )


def test_the_file_has_the_same_bytes_on_every_system(tmp_path: Path) -> None:
    path = tmp_path / "case.jsonl"
    RecordedGateway(Recordings(path), Ollama(CHAT).gateway).chat("m", HELLO, [])
    data = path.read_bytes()
    assert b"\r" not in data
    assert data.count(b"\n") == 1
    assert "dólares".encode() in data


def test_a_timeout_is_saved_and_tried_again_only_when_recording(tmp_path: Path) -> None:
    path = tmp_path / "case.jsonl"
    ollama = Ollama(httpx.ReadTimeout("slow"), CHAT)
    with pytest.raises(NotRun, match="ReadTimeout"):
        RecordedGateway(Recordings(path), ollama.gateway).chat("m", HELLO, [])
    with pytest.raises(NotRun, match=r"recorded failure: .*ReadTimeout"):
        replay(path).chat("m", HELLO, [])
    RecordedGateway(Recordings(path), ollama.gateway).chat("m", HELLO, [])
    assert replay(path).chat("m", HELLO, []).content


def test_an_error_from_ollama_is_saved(tmp_path: Path) -> None:
    path = tmp_path / "case.jsonl"
    with pytest.raises(NotRun, match="HTTP 500"):
        RecordedGateway(Recordings(path), Ollama(500).gateway).embed_query("late")
    with pytest.raises(NotRun, match=r"recorded failure: .*HTTP 500"):
        replay(path).embed_query("late")


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (httpx.ConnectError("refused"), RecordingStopped),
        (httpx.RemoteProtocolError("Ollama closed the connection"), NotRun),
    ],
)
def test_a_lost_connection_is_not_saved(
    tmp_path: Path, error: Exception, expected: type[Exception]
) -> None:
    path = tmp_path / "case.jsonl"
    with pytest.raises(expected):
        RecordedGateway(Recordings(path), Ollama(error).gateway).embed_query("late")
    assert not path.exists()


def test_recordings_of_an_older_prompt_are_dropped(tmp_path: Path) -> None:
    path = tmp_path / "case.jsonl"
    RecordedGateway(Recordings(path), Ollama(CHAT).gateway).chat("m", HELLO, [])
    recordings = Recordings(path)
    RecordedGateway(recordings, Ollama(CHAT).gateway).chat("m", HELLO, [TOOL])
    assert path.read_text(encoding="utf-8").count("\n") == 2
    recordings.drop_unused()
    assert replay(path).chat("m", HELLO, [TOOL])
    with pytest.raises(MissingRecording):
        replay(path).chat("m", HELLO, [])
