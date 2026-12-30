"""The only way to reach a model, live or from recordings."""

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel, ConfigDict

OLLAMA_URL = "http://127.0.0.1:11434"
EMBEDDING_MODEL = "embeddinggemma-2:270m"

# A long conversation is a few thousand tokens. A prompt that does not fit is an error, never cut.
CONTEXT_TOKENS = 16_384
MAX_OUTPUT_TOKENS = 512


class ToolCall(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    arguments: dict[str, Any]


class Message(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_calls: tuple[ToolCall, ...] = ()  # Only for the assistant role.
    tool_name: str | None = None  # Only for the tool role.


class ChatReply(BaseModel):
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    prompt_tokens: int = 0
    output_tokens: int = 0


class ModelError(Exception):
    """The model gave no usable reply."""


class ModelUnreachable(ModelError):
    """Nothing answers at the address of Ollama."""


class ModelCallFailed(ModelError):
    """Ollama took the call but timed out or returned an error. A second try may do the same."""


class ModelGateway(Protocol):
    def chat(
        self, model: str, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
    ) -> ChatReply: ...

    def embed_query(self, text: str) -> list[float]: ...

    def embed_passages(self, passages: Sequence[tuple[str, str]]) -> list[list[float]]:
        """`passages` holds (title, text) pairs."""
        ...


class OllamaGateway:
    def __init__(self, http: httpx.Client | None = None) -> None:
        # The first call also loads the model from disk, and long prompts are slow on a CPU.
        self._http = http or httpx.Client(timeout=httpx.Timeout(420, connect=5))

    def chat(
        self, model: str, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
    ) -> ChatReply:
        data = self._post(
            "/api/chat",
            {
                "model": model,
                "messages": [_to_ollama(message) for message in messages],
                "tools": [{"type": "function", "function": tool} for tool in tools],
                "stream": False,
                "think": False,
                "keep_alive": "10m",
                # Without this, Ollama silently drops the oldest messages when they do not fit.
                "truncate": False,
                "options": {
                    "temperature": 0,
                    "seed": 0,
                    "presence_penalty": 0,  # The model's own default is 1.5.
                    "num_ctx": CONTEXT_TOKENS,
                    "num_predict": MAX_OUTPUT_TOKENS,
                },
            },
        )
        if data.get("done_reason") != "stop":
            raise ModelError(f"the reply is incomplete: {data.get('done_reason')}")
        message = data["message"]
        return ChatReply(
            content=message.get("content") or "",
            tool_calls=tuple(
                ToolCall(name=c["function"]["name"], arguments=c["function"].get("arguments") or {})
                for c in message.get("tool_calls") or []
            ),
            prompt_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
        )

    # The prefixes are the ones the model card gives for document search.
    def embed_query(self, text: str) -> list[float]:
        return self._embed([f"task: search result | query: {text}"])[0]

    def embed_passages(self, passages: Sequence[tuple[str, str]]) -> list[list[float]]:
        return self._embed([f"title: {title} | text: {text}" for title, text in passages])

    def _embed(self, texts: list[str]) -> list[list[float]]:
        data = self._post(
            "/api/embed", {"model": EMBEDDING_MODEL, "input": texts, "truncate": False}
        )
        embeddings: list[list[float]] = data["embeddings"]
        return embeddings

    def installed_models(self) -> dict[str, str]:
        """Model name to digest. The name alone can point to another build later."""
        try:
            response = self._http.get(OLLAMA_URL + "/api/tags").raise_for_status()
        except httpx.HTTPError as error:
            raise ModelUnreachable(f"Ollama call failed: {type(error).__name__}") from error
        return {model["name"]: model["digest"] for model in response.json()["models"]}

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self._http.post(OLLAMA_URL + path, json=body)
        except httpx.HTTPError as error:
            kinds: dict[type[httpx.HTTPError], type[ModelError]] = {
                httpx.ConnectError: ModelUnreachable,
                httpx.ConnectTimeout: ModelUnreachable,
                httpx.ReadTimeout: ModelCallFailed,
            }
            kind = kinds.get(type(error), ModelError)
            raise kind(f"Ollama call failed: {type(error).__name__}: {error}") from error
        if response.is_error:
            raise ModelCallFailed(
                f"Ollama returned HTTP {response.status_code}: {response.text[:300]}"
            )
        try:
            data: dict[str, Any] = response.json()
        except json.JSONDecodeError as error:
            raise ModelError("Ollama returned something that is not JSON") from error
        return data


def _to_ollama(message: Message) -> dict[str, Any]:
    result: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_calls:
        result["tool_calls"] = [{"function": call.model_dump()} for call in message.tool_calls]
    if message.tool_name:
        result["tool_name"] = message.tool_name
    return result


class NotRun(Exception):
    """The case could not be run, for a reason that is not the agent's.

    Not a ModelError: the agent handles those inside a tool and carries on, and the case would then
    be graded on a conversation that never had a chance.
    """


class MissingRecording(NotRun):
    """Replay was asked for a call that nobody recorded."""


class RecordingStopped(Exception):
    """Ollama is gone, so every other case would fail too. Not a ModelError, see NotRun."""


class Recording(BaseModel):
    """One call to Ollama. Either the reply as it came, or the failure."""

    key: str
    call: str  # For people who read the file. Not used.
    reply: dict[str, Any] | None = None
    error: str | None = None


def recording_key(path: str, body: dict[str, Any]) -> str:
    """The same on every system: it depends on the request only, not on files or line ends."""
    # How long the model stays loaded does not change the reply. Everything else may.
    request = {name: value for name, value in body.items() if name != "keep_alive"}
    return hashlib.sha256(json.dumps([path, request], sort_keys=True).encode()).hexdigest()


class Recordings:
    """The recorded calls of one conversation, in one JSON Lines file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._used: dict[str, Recording] = {}
        self._all: dict[str, Recording] = {}
        if path.exists():
            # Not splitlines, which also splits at some characters inside a reply.
            for line in path.read_text(encoding="utf-8").split("\n"):
                if line:
                    recording = Recording.model_validate_json(line)
                    self._all[recording.key] = recording

    def find(self, key: str) -> Recording | None:
        found = self._all.get(key)
        if found:
            self._used[key] = found
        return found

    def tool_calls(self, name: str) -> list[ToolCall]:
        """The calls of one tool that the model asked for, in order."""
        return [
            ToolCall(name=name, arguments=call["function"].get("arguments") or {})
            for recording in self._all.values()
            for call in ((recording.reply or {}).get("message") or {}).get("tool_calls") or []
            if call["function"]["name"] == name
        ]

    def save(self, recording: Recording) -> None:
        self._all[recording.key] = self._used[recording.key] = recording
        self._write()

    def drop_unused(self) -> None:
        """Call it after a complete conversation, to remove recordings of an older prompt."""
        if list(self._all) != list(self._used):
            self._all = dict(self._used)
            self._write()

    def _write(self) -> None:
        """Replace the file in one step, so that stopping halfway cannot damage it."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        lines = [r.model_dump_json(exclude_none=True) + "\n" for r in self._all.values()]
        temporary.write_text("".join(lines), encoding="utf-8", newline="\n")
        temporary.replace(self.path)


class RecordedGateway(OllamaGateway):
    """Answers from recordings. With `live`, it calls the model for what is missing and saves it.

    Without `live` it has no way to reach a model.
    """

    def __init__(self, recordings: Recordings, live: OllamaGateway | None = None) -> None:
        # The parent's __init__ is skipped on purpose: it would open an HTTP client.
        self._recordings = recordings
        self._live = live
        self.live_calls = 0
        self.model_seconds = 0.0  # As recorded, so a replay reports the time of the live call.

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        key = recording_key(path, body)
        found = self._recordings.find(key)
        if self._live and (found is None or found.error):  # A failed call gets another try.
            found = self._record(self._live, key, path, body)
        if found is None:
            raise MissingRecording(
                f"no recording in {self._recordings.path.name} for {_describe(path, body)}"
            )
        if found.reply is None:
            raise NotRun(f"recorded failure: {found.error}")
        self.model_seconds += found.reply.get("total_duration", 0) / 1e9
        return found.reply

    def _record(self, live: OllamaGateway, key: str, path: str, body: dict[str, Any]) -> Recording:
        self.live_calls += 1
        call = _describe(path, body)
        try:
            recording = Recording(key=key, call=call, reply=live._post(path, body))
        except ModelCallFailed as error:
            recording = Recording(key=key, call=call, error=str(error))
        except ModelUnreachable as error:
            raise RecordingStopped(str(error)) from error
        except ModelError as error:
            raise NotRun(str(error)) from error
        self._recordings.save(recording)
        return recording


def _describe(path: str, body: dict[str, Any]) -> str:
    if "messages" in body:
        last = body["messages"][-1]
        text = f"message {len(body['messages'])} ({last['role']}): {last['content']}"
    else:
        text = f"{len(body['input'])} texts: {body['input'][0]}"
    return f"{path} {body['model']}, {' '.join(text.split())[:100]}"
