"""The only way to reach a model. Phase 3 adds recording and replay here."""

import json
from collections.abc import Sequence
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

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self._http.post(OLLAMA_URL + path, json=body)
        except httpx.HTTPError as error:
            raise ModelError(f"Ollama call failed: {type(error).__name__}: {error}") from error
        if response.is_error:
            raise ModelError(f"Ollama returned HTTP {response.status_code}: {response.text[:300]}")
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
