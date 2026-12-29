"""The Ollama gateway against fake HTTP replies."""

import json
from typing import Any

import httpx
import pytest

from support_agent_evals.gateway import (
    CONTEXT_TOKENS,
    ChatReply,
    Message,
    ModelError,
    OllamaGateway,
    ToolCall,
)

CALL = ToolCall(name="get_order", arguments={"order_id": "ORD-1"})
HELLO = [Message(role="user", content="hello")]


def gateway(reply: dict[str, Any], status: int = 200) -> tuple[OllamaGateway, list[dict[str, Any]]]:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(status, json=reply)

    return OllamaGateway(httpx.Client(transport=httpx.MockTransport(handler))), bodies


def test_chat_settings_and_reply() -> None:
    reply = {
        "message": {"content": "", "tool_calls": [{"function": CALL.model_dump()}]},
        "done_reason": "stop",
        "prompt_eval_count": 5,
        "eval_count": 7,
    }
    ollama, bodies = gateway(reply)
    history = [
        *HELLO,
        Message(role="assistant", content="", tool_calls=(CALL,)),
        Message(role="tool", content="{}", tool_name="get_order"),
    ]
    assert ollama.chat("some-model", history, [{"name": "get_order"}]) == ChatReply(
        tool_calls=(CALL,), prompt_tokens=5, output_tokens=7
    )
    body = bodies[0]
    assert body["model"] == "some-model"
    assert body["think"] is False
    assert body["truncate"] is False
    assert body["options"]["temperature"] == 0
    assert body["options"]["num_ctx"] == CONTEXT_TOKENS
    assert body["tools"] == [{"type": "function", "function": {"name": "get_order"}}]
    assert body["messages"][1]["tool_calls"] == [{"function": CALL.model_dump()}]
    assert body["messages"][2] == {"role": "tool", "content": "{}", "tool_name": "get_order"}


def test_a_prompt_that_does_not_fit_is_an_error() -> None:
    ollama, _ = gateway({"error": "request exceeds the available context size"}, status=400)
    with pytest.raises(ModelError, match="exceeds the available context size"):
        ollama.chat("m", HELLO, [])


def test_a_reply_that_was_cut_is_an_error() -> None:
    ollama, _ = gateway({"message": {"content": "You can"}, "done_reason": "length"})
    with pytest.raises(ModelError, match="incomplete: length"):
        ollama.chat("m", HELLO, [])


def test_embedding_prefixes() -> None:
    ollama, bodies = gateway({"embeddings": [[0.5, 1.0]]})
    assert ollama.embed_query("late parcel") == [0.5, 1.0]
    ollama.embed_passages([("Returns", "30 days")])
    assert [body["input"] for body in bodies] == [
        ["task: search result | query: late parcel"],
        ["title: Returns | text: 30 days"],
    ]
    assert all(body["truncate"] is False for body in bodies)


def test_tests_cannot_reach_a_live_model() -> None:
    with pytest.raises(ModelError, match="Ollama call failed"):
        OllamaGateway().embed_query("hello")
