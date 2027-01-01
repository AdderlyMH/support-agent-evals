"""The only way to reach Gemini, live or from recordings. The judge and the comparisons use it.

The key goes into a request header and nowhere else: not into an address, a recording or an error.
"""

import datetime as dt
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from support_agent_evals.gateway import (
    MissingRecording,
    Recording,
    Recordings,
    RecordingStopped,
    recording_key,
)

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"
JUDGE_MODEL = "gemini-3.5-flash-lite"

REQUESTS_PER_MINUTE = 15
REQUESTS_PER_DAY = 500
# A little more than a minute divided by the limit, because clocks differ.
PAUSE_SECONDS = 60 / REQUESTS_PER_MINUTE + 0.2
TRIES = 4
MAX_OUTPUT_TOKENS = 4096
THINKING_LEVEL = "minimal"  # The default of this model.


def pacific_day() -> str:
    """Google resets the daily limit at midnight Pacific time."""
    return dt.datetime.now(ZoneInfo("America/Los_Angeles")).date().isoformat()


class DailyCount:
    """How many requests were sent today, over all commands. A retry counts too."""

    def __init__(self, path: Path, today: Callable[[], str] = pacific_day) -> None:
        self._path = path
        self._today = today

    def used(self) -> int:
        if not self._path.exists():
            return 0
        saved = json.loads(self._path.read_text(encoding="utf-8"))
        return int(saved["requests"]) if saved["day"] == self._today() else 0

    def add(self) -> None:
        used = self.used()
        if used >= REQUESTS_PER_DAY:
            raise RecordingStopped(
                f"the daily limit of {REQUESTS_PER_DAY} requests is reached. It starts again at"
                " midnight Pacific time"
            )
        self._path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"day": self._today(), "requests": used + 1})
        self._path.write_text(text, encoding="utf-8", newline="\n")


class GeminiClient:
    """Live calls, slowed down to the limits. Everything that cannot go on is RecordingStopped."""

    def __init__(
        self,
        api_key: str,
        count: DailyCount,
        http: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._api_key = api_key
        self._count = count
        self._http = http or httpx.Client(timeout=httpx.Timeout(120, connect=10))
        self._sleep = sleep
        self._clock = clock
        self._next = 0.0  # When the next request may start.

    def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        problem = ""
        for attempt in range(1, TRIES + 1):
            self._wait()
            self._count.add()
            pause = 10.0 * attempt
            try:
                response = self._http.post(
                    f"{GEMINI_URL}/{path}", json=body, headers={"x-goog-api-key": self._api_key}
                )
            except httpx.HTTPError as error:
                problem = type(error).__name__  # The text could hold parts of the request.
            else:
                if response.is_success:
                    data: dict[str, Any] = response.json()
                    return data
                problem = f"HTTP {response.status_code}: {self._message(response)}"
                if response.status_code == 429:
                    if "PerDay" in response.text:
                        raise RecordingStopped("Google says that the daily limit is reached")
                    pause = max(pause, _retry_delay(response.text))
                elif response.status_code < 500:
                    raise RecordingStopped(problem)  # A wrong key or request fails every time.
            if attempt < TRIES:
                self._next = self._clock() + pause
        raise RecordingStopped(f"no answer after {TRIES} tries. Last problem: {problem}")

    def _wait(self) -> None:
        delay = self._next - self._clock()
        if delay > 0:
            self._sleep(delay)
        self._next = max(self._next, self._clock()) + PAUSE_SECONDS

    def _message(self, response: httpx.Response) -> str:
        try:
            message = str(response.json()["error"]["message"])
        except (ValueError, KeyError, TypeError):
            message = "no details"
        return message.replace(self._api_key, "[key]")[:300]


def _retry_delay(text: str) -> float:
    found = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', text)
    return float(found[1]) if found else 60.0


@dataclass(frozen=True)
class GeminiReply:
    data: dict[str, Any] | None  # None if the reply is not usable JSON.
    model_version: str  # As Google returned it.


class RecordedGemini:
    """Answers from recordings. With `live`, it asks Gemini for what is missing and saves it."""

    def __init__(self, recordings: Recordings, live: GeminiClient | None = None) -> None:
        self._recordings = recordings
        self._live = live

    def ask(
        self,
        prompt: str,
        schema: dict[str, Any],
        *,
        call: str,
        system: str | None = None,
        repeat: int = 0,
        thinking: str = THINKING_LEVEL,
    ) -> GeminiReply:
        """`call` is for people who read the recordings. `repeat` asks the same thing again."""
        path, body, key = _request(prompt, schema, system, repeat, thinking)
        found = self._recordings.find(key)
        if found is None:
            if self._live is None:
                raise MissingRecording(f"no recording in {self._recordings.path} for {call}")
            reply = _without_signatures(self._live.post(path, body))
            found = Recording(key=key, call=call, reply=reply)
            self._recordings.save(found)
        return _read(found.reply or {})

    def has(
        self,
        prompt: str,
        schema: dict[str, Any],
        *,
        system: str | None = None,
        repeat: int = 0,
        thinking: str = THINKING_LEVEL,
    ) -> bool:
        key = _request(prompt, schema, system, repeat, thinking)[2]
        return self._recordings.find(key) is not None


def _request(
    prompt: str, schema: dict[str, Any], system: str | None, repeat: int, thinking: str
) -> tuple[str, dict[str, Any], str]:
    path = f"models/{JUDGE_MODEL}:generateContent"
    # No temperature: Google documents that this model ignores it.
    body: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "maxOutputTokens": MAX_OUTPUT_TOKENS,
            "thinkingConfig": {"thinkingLevel": thinking},
            "responseMimeType": "application/json",
            "responseJsonSchema": schema,
        },
    }
    if system is not None:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    return path, body, recording_key(f"{path}#{repeat}" if repeat else path, body)


def _without_signatures(reply: dict[str, Any]) -> dict[str, Any]:
    """Drop the encrypted thoughts. They are long, and nothing can read them."""
    for candidate in reply.get("candidates", []):
        for part in candidate.get("content", {}).get("parts", []):
            part.pop("thoughtSignature", None)
    return reply


def _read(reply: dict[str, Any]) -> GeminiReply:
    version = str(reply.get("modelVersion", "unknown"))
    candidate = (reply.get("candidates") or [{}])[0]
    parts = candidate.get("content", {}).get("parts", [])
    text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
    try:
        data = json.loads(text) if candidate.get("finishReason") == "STOP" else None
    except json.JSONDecodeError:
        data = None
    return GeminiReply(data if isinstance(data, dict) else None, version)
