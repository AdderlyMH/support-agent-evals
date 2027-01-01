"""The Gemini gateway: the key, the limits, recording and replay. The HTTP replies are fake."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from support_agent_evals import gemini
from support_agent_evals.gateway import MissingRecording, Recordings, RecordingStopped
from support_agent_evals.gemini import DailyCount, GeminiClient, RecordedGemini

KEY = "secret-key-123"
SCHEMA = {"type": "object"}


def says(data: Any, finish: str = "STOP") -> dict[str, Any]:
    part = {"text": json.dumps(data), "thoughtSignature": "long"}
    return {
        "candidates": [{"content": {"parts": [part]}, "finishReason": finish}],
        "modelVersion": "gemini-3.5-flash-lite-001",
    }


def error(status: int, message: str, details: Any = None) -> httpx.Response:
    body = {"error": {"code": status, "message": message, "details": details}}
    return httpx.Response(status, json=body)


class Google:
    """Fake replies in order, and a clock that moves only when the client sleeps."""

    def __init__(self, folder: Path, *replies: Any, day: str = "2026-12-31") -> None:
        self.replies = list(replies)
        self.requests: list[httpx.Request] = []
        self.times: list[float] = []
        self.now = 100.0
        self.day = day
        self.count = DailyCount(folder / "count.json", lambda: self.day)
        http = httpx.Client(transport=httpx.MockTransport(self._handle))
        self.client = GeminiClient(KEY, self.count, http, self._sleep, lambda: self.now)

    def _sleep(self, seconds: float) -> None:
        self.now += seconds

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.times.append(self.now)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)


def ask(google: Google | None, path: Path, prompt: str = "Hi", repeat: int = 0) -> Any:
    gateway = RecordedGemini(Recordings(path), google.client if google else None)
    return gateway.ask(prompt, SCHEMA, call="answer-001 grounded", repeat=repeat)


def test_the_key_is_in_a_header_and_nowhere_else(tmp_path: Path) -> None:
    google = Google(tmp_path, says({"verdict": "yes"}), error(400, f"bad key {KEY}"))
    ask(google, tmp_path / "a.jsonl")
    request = google.requests[0]
    assert request.headers["x-goog-api-key"] == KEY
    assert KEY not in str(request.url) + request.content.decode()
    with pytest.raises(RecordingStopped) as caught:
        ask(google, tmp_path / "a.jsonl", "other")
    assert "bad key [key]" in str(caught.value)
    assert KEY not in str(caught.value) + repr(google.client)
    for path in tmp_path.iterdir():
        assert KEY not in path.read_text(encoding="utf-8")


def test_a_network_error_does_not_show_the_request(tmp_path: Path) -> None:
    google = Google(tmp_path, *[httpx.ConnectError(f"failed with {KEY}")] * 4)
    with pytest.raises(RecordingStopped, match="ConnectError") as caught:
        ask(google, tmp_path / "a.jsonl")
    assert KEY not in str(caught.value)


def test_replay_gives_the_recorded_reply_and_the_model_version(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    google = Google(tmp_path, says({"verdict": "sí"}))
    recorded = ask(google, path)
    assert recorded.data == {"verdict": "sí"}
    assert recorded.model_version == "gemini-3.5-flash-lite-001"
    assert ask(google, path) == ask(None, path) == recorded
    assert len(google.requests) == 1
    assert "thoughtSignature" not in path.read_text(encoding="utf-8")


def test_a_missing_recording_is_an_error_and_not_a_call(tmp_path: Path) -> None:
    ask(Google(tmp_path, says({})), tmp_path / "a.jsonl")
    for changed in ({"prompt": "other"}, {"repeat": 1}):
        with pytest.raises(MissingRecording, match="answer-001 grounded"):
            ask(None, tmp_path / "a.jsonl", **changed)


def test_a_repeat_is_asked_again(tmp_path: Path) -> None:
    google = Google(tmp_path, says({"n": 1}), says({"n": 2}))
    found = [ask(google, tmp_path / "a.jsonl", repeat=n).data for n in (0, 1, 0, 1)]
    assert found == [{"n": 1}, {"n": 2}, {"n": 1}, {"n": 2}]


@pytest.mark.parametrize("reply", [says({}, "MAX_TOKENS"), says([1]), {"promptFeedback": {}}])
def test_a_reply_that_cannot_be_used_has_no_data(tmp_path: Path, reply: dict[str, Any]) -> None:
    assert ask(Google(tmp_path, reply), tmp_path / "a.jsonl").data is None


def test_no_more_than_15_requests_in_any_minute(tmp_path: Path) -> None:
    google = Google(tmp_path, *[says({})] * 40)
    for n in range(40):
        ask(google, tmp_path / "a.jsonl", f"question {n}")
    for start in google.times:
        assert sum(start <= time < start + 60 for time in google.times) <= 15


def test_it_stops_at_the_daily_limit_and_goes_on_the_next_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gemini, "REQUESTS_PER_DAY", 2)
    path = tmp_path / "a.jsonl"
    google = Google(tmp_path, *[says({})] * 3)
    ask(google, path, "1")
    # Another command on the same day counts on.
    second = Google(tmp_path, says({}))
    ask(second, path, "2")
    with pytest.raises(RecordingStopped, match="daily limit of 2"):
        ask(second, path, "3")
    assert len(second.requests) == 1
    ask(second, path, "1")  # What is recorded still works.
    second.day = "2027-01-01"
    second.replies = [says({})]
    ask(second, path, "3")
    assert second.count.used() == 1


def test_a_minute_limit_waits_and_a_day_limit_stops(tmp_path: Path) -> None:
    details = [{"retryDelay": "37s"}, {"quotaId": "RequestsPerMinute"}]
    google = Google(tmp_path, error(429, "slow down", details), says({}))
    ask(google, tmp_path / "a.jsonl")
    assert google.times[1] - google.times[0] >= 37
    assert google.count.used() == 2  # A refused request counts too.
    day = Google(tmp_path, error(429, "quota", [{"quotaId": "GenerateRequestsPerDayPerModel"}]))
    with pytest.raises(RecordingStopped, match="daily limit"):
        ask(day, tmp_path / "b.jsonl")
    assert not (tmp_path / "b.jsonl").exists()


def test_a_server_error_is_tried_again_and_a_wrong_request_is_not(tmp_path: Path) -> None:
    google = Google(tmp_path, error(503, "busy"), httpx.ReadTimeout("slow"), says({"ok": 1}))
    assert ask(google, tmp_path / "a.jsonl").data == {"ok": 1}
    broken = Google(tmp_path, *[error(503, "busy")] * 4)
    with pytest.raises(RecordingStopped, match="after 4 tries"):
        ask(broken, tmp_path / "b.jsonl")
    denied = Google(tmp_path, error(403, "denied"))
    with pytest.raises(RecordingStopped, match="HTTP 403: denied"):
        ask(denied, tmp_path / "b.jsonl")
    assert len(denied.requests) == 1
