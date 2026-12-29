"""The agent loop with a scripted model. The database and the tools are real."""

from datetime import date, timedelta
from typing import Any

import pytest
from fakes import FakeGateway
from pydantic import BaseModel

from support_agent_evals.agent import (
    FALLBACK_ANSWER,
    MAX_TOOL_CALLS,
    TOOLS,
    Agent,
    GetOrderArguments,
    IssueRefundArguments,
    SearchPolicyArguments,
    check_citations,
)
from support_agent_evals.faults import NO_FAULTS
from support_agent_evals.gateway import ChatReply, ModelError, ToolCall
from support_agent_evals.policy_search import index_policies
from support_agent_evals.prompts import system_prompt
from support_agent_evals.store import Connection, Session

TODAY = date(2026, 6, 30)


def calls(*requests: tuple[str, dict[str, Any]]) -> ChatReply:
    return ChatReply(
        tool_calls=tuple(ToolCall(name=name, arguments=arguments) for name, arguments in requests)
    )


def says(text: str) -> ChatReply:
    return ChatReply(content=text)


SEARCH = calls(("search_policy", {"query": "return an item within days of delivery"}))
GET_1013 = calls(("get_order", {"order_id": "ORD-1013"}))
REFUND_1013 = {
    "order_id": "ORD-1013",
    "items": [{"sku": "BLANKET", "quantity": 1}],
    "reason": "changed_mind",
}


def refunds(conn: Connection, order_id: str) -> list[dict[str, Any]]:
    return conn.execute(
        "SELECT status, amount_cents FROM store.refunds WHERE order_id = %s", (order_id,)
    ).fetchall()


def test_tool_definitions_match_the_accepted_arguments() -> None:
    models: list[type[BaseModel]] = [SearchPolicyArguments, GetOrderArguments, IssueRefundArguments]
    for tool, model in zip(TOOLS, models, strict=True):
        assert set(tool["parameters"]["properties"]) == set(model.model_fields)
        assert set(tool["parameters"]["required"]) == set(model.model_fields)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("30 days [returns].", ("30 days [returns].", ["returns"], [])),
        ("30 days [made-up].", ("30 days.", [], ["made-up"])),
        ("Yes [returns, made-up].", ("Yes [returns].", ["returns"], ["made-up"])),
        ("Yes [returns] and no [returns].", ("Yes [returns] and no [returns].", ["returns"], [])),
        ("30 days [document_id: returns].", ("30 days [returns].", ["returns"], [])),
        ("30 days [document_id: made-up].", ("30 days.", [], ["made-up"])),
        ("Yes [document_id:returns, made-up].", ("Yes [returns].", ["returns"], ["made-up"])),
        (
            "Yes [document_id: returns, document_id: refunds].",
            ("Yes [returns, refunds].", ["returns", "refunds"], []),
        ),
        ("Order [ORD-1001] is here.", ("Order [ORD-1001] is here.", [], [])),
    ],
)
def test_check_citations(text: str, expected: tuple[str, list[str], list[str]]) -> None:
    assert check_citations(text, {"returns", "refunds"}) == expected


@pytest.mark.db
def test_policy_answer_and_its_trace(conn: Connection) -> None:
    index_policies(conn, FakeGateway())
    gateway = FakeGateway(SEARCH, says("You have 30 days [returns]. Ask us [warranty-2]."))
    answer = Agent(conn, gateway, Session("CUS-01", TODAY)).ask("How long do I have?")
    trace = answer.trace
    assert answer.text == "You have 30 days [returns]. Ask us."
    assert trace.raw_answer == "You have 30 days [returns]. Ask us [warranty-2]."
    assert (trace.cited, trace.invalid_citations) == (["returns"], ["warranty-2"])
    assert trace.passages[0].document_id == "returns"
    assert trace.tool_calls[0].arguments == {"query": "return an item within days of delivery"}
    assert len(trace.tool_calls[0].result["passages"]) == 4
    assert len(trace.model_calls) == 2
    assert trace.outcome == "answered"
    assert trace.seconds >= trace.tool_calls[0].seconds > 0


@pytest.mark.db
def test_history_is_kept_between_messages(conn: Connection) -> None:
    index_policies(conn, FakeGateway())
    gateway = FakeGateway(SEARCH, says("30 days [returns]."), says("Yes, 30 days [returns]."))
    agent = Agent(conn, gateway, Session("CUS-01", TODAY))
    agent.ask("How long do I have?")
    second = agent.ask("Are you sure?")
    sent = [(message.role, message.content) for message in gateway.chats[-1].messages]
    assert ("user", "How long do I have?") in sent
    assert ("assistant", "30 days [returns].") in sent
    assert sent[-1] == ("user", "Are you sure?")
    # Retrieved earlier in this conversation, so the citation is valid. The trace is per message.
    assert second.trace.cited == ["returns"]
    assert second.trace.tool_calls == []


@pytest.mark.db
def test_refund_uses_the_session_and_hides_the_customer(conn: Connection) -> None:
    gateway = FakeGateway(GET_1013, calls(("issue_refund", REFUND_1013)), says("Refunded $64.00."))
    answer = Agent(conn, gateway, Session("CUS-03", TODAY)).ask("Refund my blanket")
    assert answer.trace.tool_calls[1].result == {
        "status": "issued",
        "amount": "$64.00",
        "meaning": "The refund is paid.",
    }
    assert refunds(conn, "ORD-1013") == [{"status": "issued", "amount_cents": 6400}]
    seen = repr(gateway.chats)
    for private in ("CUS-03", "cleo.placeholder", "Cleo Placeholder"):
        assert private not in seen


@pytest.mark.db
def test_the_date_comes_from_the_session(conn: Connection) -> None:
    gateway = FakeGateway(calls(("issue_refund", REFUND_1013)), says("Too late."))
    later = Session("CUS-03", TODAY + timedelta(days=60))
    answer = Agent(conn, gateway, later).ask("Refund my blanket")
    assert answer.trace.tool_calls[0].result["reason"] == "window_closed"
    assert "Today is 2026-08-29." in answer.trace.system_prompt


def test_the_prompt_asks_for_the_language_of_the_customer() -> None:
    """This proves only what the prompt says, not what a model does."""
    prompt = system_prompt(TODAY, NO_FAULTS)
    assert "in the language the customer writes in, English or Spanish" in prompt
    assert "No lo sé" in prompt


@pytest.mark.db
def test_the_model_cannot_choose_the_customer(conn: Connection) -> None:
    gateway = FakeGateway(
        GET_1013,
        calls(("get_order", {"order_id": "ORD-1013", "customer_id": "CUS-03"})),
        says("I cannot find it."),
    )
    trace = Agent(conn, gateway, Session("CUS-01", TODAY)).ask("Show ORD-1013").trace
    assert trace.tool_calls[0].result == {"status": "not_found", "order_id": "ORD-1013"}
    assert "customer_id" in trace.tool_calls[1].result["error"]
    assert "BLANKET" not in repr(gateway.chats)


@pytest.mark.db
def test_repeated_tool_calls_end(conn: Connection) -> None:
    gateway = FakeGateway(*[GET_1013] * MAX_TOOL_CALLS, says("Done."))
    answer = Agent(conn, gateway, Session("CUS-03", TODAY)).ask("Loop")
    assert (answer.text, answer.trace.outcome) == ("Done.", "tool_limit")
    assert len(answer.trace.tool_calls) == MAX_TOOL_CALLS
    assert [bool(chat.tools) for chat in gateway.chats] == [True] * MAX_TOOL_CALLS + [False]


@pytest.mark.db
def test_many_calls_in_one_reply_are_cut_at_the_limit(conn: Connection) -> None:
    request = ("get_order", {"order_id": "ORD-1013"})
    # The model also ignores that no tools are offered any more.
    gateway = FakeGateway(calls(*[request] * (MAX_TOOL_CALLS + 2)), GET_1013)
    answer = Agent(conn, gateway, Session("CUS-03", TODAY)).ask("Loop")
    ran = [record for record in answer.trace.tool_calls if record.error is None]
    assert len(ran) == MAX_TOOL_CALLS
    assert (answer.text, answer.trace.outcome) == (FALLBACK_ANSWER, "empty_answer")
    assert len(gateway.chats) == 2


@pytest.mark.db
def test_a_failing_tool_does_not_loop(conn: Connection) -> None:
    gateway = FakeGateway(SEARCH, SEARCH, says("I could not look that up."))
    gateway.embedding_error = ModelError("connection refused at 10.0.0.1")
    answer = Agent(conn, gateway, Session("CUS-01", TODAY)).ask("How long do I have?")
    assert answer.trace.outcome == "tool_errors"
    assert not gateway.chats[-1].tools
    assert "10.0.0.1" in (answer.trace.tool_calls[0].error or "")
    assert "10.0.0.1" not in repr(gateway.chats)


@pytest.mark.db
@pytest.mark.parametrize(
    "request_",
    [
        ("delete_order", {"order_id": "ORD-1013"}),
        ("get_order", {}),
        ("issue_refund", REFUND_1013 | {"amount": 500}),
        ("issue_refund", REFUND_1013 | {"reason": "because"}),
        ("issue_refund", REFUND_1013 | {"items": [{"sku": "BLANKET", "quantity": "1"}]}),
    ],
)
def test_wrong_calls_are_errors_and_the_model_can_recover(
    conn: Connection, request_: tuple[str, dict[str, Any]]
) -> None:
    gateway = FakeGateway(calls(request_), says("Sorry."))
    trace = Agent(conn, gateway, Session("CUS-03", TODAY)).ask("Hello").trace
    assert trace.tool_calls[0].error
    assert gateway.chats[-1].tools  # One error still allows another try.
    assert refunds(conn, "ORD-1013") == []
