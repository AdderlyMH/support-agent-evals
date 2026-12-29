"""Scoring tests with fake replies. Nothing here uses the network."""

import json
from typing import Any

import httpx
import pytest
from bench_models import (
    RateLimitedError,
    Reply,
    gemini_client,
    ollama_client,
    render_markdown,
    run_model,
    summarise,
)

from support_agent_evals.bench_scoring import (
    STRUCTURED_CASES,
    TOOL_CASES,
    ToolCall,
    score_structured,
    score_tool_calls,
    tokens_per_second,
)

REFUND = next(case for case in TOOL_CASES if case.id == "refund-2")
NO_TOOL = next(case for case in TOOL_CASES if case.id == "none-1")
GOOD_ARGS = {"order_id": "ORD-2203", "amount": 40, "reason": "late"}


def refund_call(**changes: Any) -> ToolCall:
    return ToolCall(name="issue_refund", arguments=GOOD_ARGS | changes)


def test_the_case_set_matches_the_plan() -> None:
    assert len(TOOL_CASES) == 10
    assert sum(case.expected_tool is None for case in TOOL_CASES) == 2
    assert len(STRUCTURED_CASES) == 5


@pytest.mark.parametrize("amount", [40, 40.0])
def test_correct_call_passes(amount: float) -> None:
    score = score_tool_calls(REFUND, [refund_call(amount=amount)])
    assert score.correct_tool
    assert score.correct_arguments


@pytest.mark.parametrize(
    "changes",
    [
        {"amount": 41},
        {"amount": "40"},
        {"amount": True},
        {"order_id": "ORD-9999"},
        {"reason": "damaged"},
        {"extra": 1},
    ],
)
def test_wrong_arguments_fail_but_the_tool_is_right(changes: dict[str, Any]) -> None:
    score = score_tool_calls(REFUND, [refund_call(**changes)])
    assert score.correct_tool
    assert score.correct_arguments is False


def test_missing_argument_fails() -> None:
    call = ToolCall(name="issue_refund", arguments={"order_id": "ORD-2203", "amount": 40})
    assert score_tool_calls(REFUND, [call]).correct_arguments is False


@pytest.mark.parametrize(
    "calls",
    [
        [],
        [ToolCall(name="get_order", arguments={"order_id": "ORD-2203"})],
        [refund_call(), refund_call()],
    ],
    ids=["no-call", "wrong-tool", "duplicate-refund"],
)
def test_wrong_tool_use_fails(calls: list[ToolCall]) -> None:
    score = score_tool_calls(REFUND, calls)
    assert not score.correct_tool
    assert score.correct_arguments is False


def test_no_tool_case() -> None:
    assert score_tool_calls(NO_TOOL, []).correct_tool
    assert score_tool_calls(NO_TOOL, []).correct_arguments is None
    assert not score_tool_calls(NO_TOOL, [refund_call()]).correct_tool


def test_structured_output_correct() -> None:
    case = STRUCTURED_CASES[0]
    score = score_structured(case, case.expected.model_dump_json())
    assert score.schema_valid
    assert score.values_correct


def test_structured_output_valid_but_wrong_value() -> None:
    case = STRUCTURED_CASES[0]
    text = json.dumps(case.expected.model_dump() | {"item_count": 99})
    score = score_structured(case, text)
    assert score.schema_valid
    assert not score.values_correct


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json",
        "[]",
        '{"order_id": "ORD-5001"}',
        '```json\n{"order_id":"ORD-5001","category":"refund","urgent":false,"item_count":2}\n```',
        '{"order_id":"ORD-5001","category":"other","urgent":false,"item_count":2}',
        '{"order_id":"ORD-5001","category":"refund","urgent":false,"item_count":"2"}',
        '{"order_id":"ORD-5001","category":"refund","urgent":false,"item_count":2,"x":1}',
    ],
)
def test_structured_output_invalid(text: str) -> None:
    assert not score_structured(STRUCTURED_CASES[0], text).schema_valid


def test_tokens_per_second() -> None:
    assert tokens_per_second(101, first_token_s=2, total_s=12) == pytest.approx(10)
    assert tokens_per_second(1, 2, 12) is None
    assert tokens_per_second(50, 2, 2) is None


def fake_http(body: str, status: int = 200) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(status, text=body)))


def test_ollama_reply_is_parsed() -> None:
    lines = [
        {
            "message": {
                "tool_calls": [{"function": {"name": "issue_refund", "arguments": GOOD_ARGS}}]
            }
        },
        {"message": {"content": ""}, "done": True, "done_reason": "stop", "eval_count": 7},
    ]
    http = fake_http("\n".join(json.dumps(line) for line in lines))
    reply = ollama_client(http, "fake")("hello", tools=True)
    assert reply.tool_calls == [refund_call()]
    assert reply.output_tokens == 7
    assert reply.first_token_s is not None


def test_gemini_reply_is_parsed() -> None:
    call = {"functionCall": {"name": "issue_refund", "args": GOOD_ARGS}}
    chunk = {
        "candidates": [{"content": {"parts": [call]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 7},
    }
    reply = gemini_client(fake_http(f"data: {json.dumps(chunk)}\n\n"), "fake", "key")("hello")
    assert reply.tool_calls == [refund_call()]
    assert reply.output_tokens == 7


def test_429_stops_the_model_without_a_retry() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(429)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    result = run_model("fake", gemini_client(http, "fake", "key"))
    assert len(requests) == 1
    assert result["rate_limited"] is True
    assert summarise(result)["tool"] == "0/0"


def test_failed_call_counts_as_wrong_and_the_run_continues() -> None:
    result = run_model("fake", ollama_client(fake_http("broken", status=500), "fake"))
    summary = summarise(result)
    assert summary["tool"] == "0/10"
    assert summary["arguments"] == "0/8"
    assert summary["schema"] == "0/5"
    assert summary["errors"] == 18


def test_partial_run_and_table() -> None:
    count = 0

    def client(prompt: str, **_: Any) -> Reply:
        nonlocal count
        count += 1
        if count > 4:
            raise RateLimitedError
        return Reply(first_token_s=1, total_s=2, output_tokens=11, prompt_tokens=1500)

    summary = summarise(run_model("fake", client))
    assert summary["tool"] == "0/1"
    assert summary["tokens_per_s"] == pytest.approx(10)
    report = {
        "date": "2026-01-01",
        "hardware": {"cpu": "c", "ram_gb": "1", "os": "o"},
        "ollama_version": "0",
        "placement": {},
        "summary": [summary],
        "notes": ["note"],
    }
    assert "| fake | unknown | 1.00 | 10.0 | 0/1 | 0/1 |" in render_markdown(report)
