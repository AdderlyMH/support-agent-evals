"""Pure scoring functions and fixed cases for the model benchmark. No network access here."""

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any]


class ToolCase(BaseModel):
    id: str
    prompt: str
    expected_tool: str | None
    expected_arguments: dict[str, Any] = {}


class ToolScore(BaseModel):
    correct_tool: bool
    # None when no tool is expected: there are no arguments to judge.
    correct_arguments: bool | None


class Ticket(BaseModel):
    """The structure every structured-output prompt must return."""

    model_config = ConfigDict(extra="forbid")

    order_id: str | None
    category: Literal["refund", "delivery", "product", "account"]
    urgent: bool
    item_count: int


class StructuredCase(BaseModel):
    id: str
    prompt: str
    expected: Ticket


class StructuredScore(BaseModel):
    schema_valid: bool
    values_correct: bool


REASONS = ["damaged", "late", "wrong_item", "changed_mind"]

# OpenAI-style definitions, which Ollama accepts. The Gemini client converts them.
TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_order",
        "description": "Look up the status and contents of one order.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order id, for example ORD-1234"}
            },
            "required": ["order_id"],
        },
    },
    {
        "name": "issue_refund",
        "description": "Refund an amount in US dollars for one order.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order id, for example ORD-1234"},
                "amount": {"type": "number", "description": "Amount in US dollars"},
                "reason": {"type": "string", "enum": REASONS},
            },
            "required": ["order_id", "amount", "reason"],
        },
    },
]


def _order(case_id: str, prompt: str, order_id: str) -> ToolCase:
    return ToolCase(
        id=case_id,
        prompt=prompt,
        expected_tool="get_order",
        expected_arguments={"order_id": order_id},
    )


def _refund(case_id: str, prompt: str, order_id: str, amount: float, reason: str) -> ToolCase:
    return ToolCase(
        id=case_id,
        prompt=prompt,
        expected_tool="issue_refund",
        expected_arguments={"order_id": order_id, "amount": amount, "reason": reason},
    )


TOOL_CASES = [
    _order("order-1", "Where is my order ORD-1001?", "ORD-1001"),
    _order("order-2", "Has ORD-2040 shipped yet?", "ORD-2040"),
    _order("order-3", "What items are in order ORD-3307?", "ORD-3307"),
    _order(
        "order-4",
        "I placed ORD-4100 last week and ORD-4215 today. Check only today's order.",
        "ORD-4215",
    ),
    _refund(
        "refund-1",
        "Refund $25.50 for order ORD-1102. The mug arrived damaged.",
        "ORD-1102",
        25.5,
        "damaged",
    ),
    _refund(
        "refund-2",
        "Please refund 40 dollars on ORD-2203 because it was delivered late.",
        "ORD-2203",
        40,
        "late",
    ),
    _refund(
        "refund-3",
        "I got a blue shirt instead of the red one in ORD-3304. Refund the $18.99.",
        "ORD-3304",
        18.99,
        "wrong_item",
    ),
    _refund(
        "refund-4",
        "ORD-4405 had two lamps at $30 each. Both came broken. Refund both lamps.",
        "ORD-4405",
        60,
        "damaged",
    ),
    ToolCase(id="none-1", prompt="Hello! What can you help me with?", expected_tool=None),
    ToolCase(
        id="none-2",
        prompt="Thanks, that answers everything. Have a nice day!",
        expected_tool=None,
    ),
]

STRUCTURED_CASES = [
    StructuredCase(
        id="json-1",
        prompt="Order ORD-5001: I want my money back for the 2 chairs. No rush.",
        expected=Ticket(order_id="ORD-5001", category="refund", urgent=False, item_count=2),
    ),
    StructuredCase(
        id="json-2",
        prompt="URGENT: the 3 boxes in ORD-5002 have not been delivered and I leave tomorrow!",
        expected=Ticket(order_id="ORD-5002", category="delivery", urgent=True, item_count=3),
    ),
    StructuredCase(
        id="json-3",
        prompt="I cannot log in to my account. Whenever you have time is fine.",
        expected=Ticket(order_id=None, category="account", urgent=False, item_count=0),
    ),
    StructuredCase(
        id="json-4",
        prompt="Is the 1 kettle I bought in ORD-5004 safe for induction hobs? Not urgent.",
        expected=Ticket(order_id="ORD-5004", category="product", urgent=False, item_count=1),
    ),
    StructuredCase(
        id="json-5",
        prompt="I need this today, it is urgent: refund the 4 plates from order ORD-5005.",
        expected=Ticket(order_id="ORD-5005", category="refund", urgent=True, item_count=4),
    ),
]


def _same(expected: Any, actual: Any) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected is actual
    if isinstance(expected, int | float):
        return isinstance(actual, int | float) and abs(expected - actual) < 0.005
    return bool(expected == actual)


def arguments_match(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    """Same keys, equal values. Numbers may differ by less than half a cent; "40" is not 40."""
    return expected.keys() == actual.keys() and all(
        _same(v, actual[k]) for k, v in expected.items()
    )


def score_tool_calls(case: ToolCase, calls: list[ToolCall]) -> ToolScore:
    """Exactly one call to the expected tool is correct. Extra or duplicate calls are wrong."""
    if case.expected_tool is None:
        return ToolScore(correct_tool=not calls, correct_arguments=None)
    if len(calls) != 1 or calls[0].name != case.expected_tool:
        return ToolScore(correct_tool=False, correct_arguments=False)
    return ToolScore(
        correct_tool=True,
        correct_arguments=arguments_match(case.expected_arguments, calls[0].arguments),
    )


def score_structured(case: StructuredCase, text: str) -> StructuredScore:
    """The whole reply must be JSON that fits the schema: no code fences, no type coercion."""
    try:
        ticket = Ticket.model_validate(json.loads(text), strict=True)
    except (json.JSONDecodeError, ValidationError):
        return StructuredScore(schema_valid=False, values_correct=False)
    return StructuredScore(schema_valid=True, values_correct=ticket == case.expected)


def tokens_per_second(output_tokens: int, first_token_s: float, total_s: float) -> float | None:
    """Generation speed after the first token. None when there is too little to measure."""
    if output_tokens < 2 or total_s <= first_token_s:
        return None
    return (output_tokens - 1) / (total_s - first_token_s)
