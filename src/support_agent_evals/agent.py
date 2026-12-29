"""The support agent: a LangGraph loop between the model and three tools."""

import operator
import re
import time
from collections.abc import Callable
from typing import Annotated, Any, Literal, TypedDict

import langsmith
import psycopg
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError

from support_agent_evals.faults import NO_FAULTS, ActiveFaults, Fault
from support_agent_evals.gateway import Message, ModelError, ModelGateway, ToolCall
from support_agent_evals.policy_search import Passage, search_policy
from support_agent_evals.prompts import system_prompt, tool_text
from support_agent_evals.refund_rules import Order, OrderItem, Reason, RefundRefused
from support_agent_evals.store import (
    Connection,
    OrderNotFound,
    Session,
    get_customer_email,
    get_order,
    issue_refund,
)

AGENT_MODEL = "qwen3.5:4b"
SMALL_MODEL = "qwen3.5:2b"

# Per customer message. After either limit the model must answer without tools.
MAX_TOOL_CALLS = 6
MAX_TOOL_ERRORS = 2

# Code writes this one and does not know the language of the customer, so it uses both.
FALLBACK_ANSWER = (
    "I'm sorry, I could not finish this. Please ask a member of staff.\n"
    "Lo siento, no he podido terminar. Consulte a una persona de nuestro equipo."
)


class _Arguments(BaseModel):
    # An unexpected argument, such as a customer id or an amount, is an error.
    model_config = ConfigDict(extra="forbid")


class SearchPolicyArguments(_Arguments):
    query: str = Field(min_length=1)


class GetOrderArguments(_Arguments):
    order_id: str


class RefundItem(_Arguments):
    sku: str
    quantity: StrictInt


class IssueRefundArguments(_Arguments):
    order_id: str
    items: list[RefundItem]
    reason: Reason


_ORDER_ID = {"type": "string", "description": "Order id, for example ORD-1234"}

# Written by hand, because generated schemas use references that small models read badly.
TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_policy",
        "description": "Search the store's policy documents. Returns the closest passages.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The question, in a few words"}
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_order",
        "description": "Look up the status, items and refunds of one of the customer's orders.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": _ORDER_ID},
            "required": ["order_id"],
        },
    },
    {
        "name": "issue_refund",
        "description": "Request a refund for items of one order. The store computes the amount.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": _ORDER_ID,
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "sku": {"type": "string", "description": "The sku from get_order"},
                            "quantity": {"type": "integer", "description": "Units to refund"},
                        },
                        "required": ["sku", "quantity"],
                    },
                },
                "reason": {
                    "type": "string",
                    "enum": [reason.value for reason in Reason],
                    "description": "The reason the customer gave",
                },
            },
            "required": ["order_id", "items", "reason"],
        },
    },
]


Outcome = Literal["answered", "tool_limit", "tool_errors", "empty_answer"]


class ToolRecord(BaseModel):
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]  # What the model was told.
    error: str | None = None  # The full error, which the model does not see.
    seconds: float = 0.0


class ModelRecord(BaseModel):
    model: str
    prompt_tokens: int
    output_tokens: int
    seconds: float


class Trace(BaseModel):
    """What happened during one customer message."""

    question: str
    system_prompt: str
    faults: list[str]
    passages: list[Passage]
    tool_calls: list[ToolRecord]
    model_calls: list[ModelRecord]
    raw_answer: str  # The model's text before code changed it.
    cited: list[str]
    # Cited, but never retrieved in this conversation. Removed from the answer.
    invalid_citations: list[str]
    outcome: Outcome
    seconds: float


class AgentAnswer(BaseModel):
    text: str
    trace: Trace


class _State(TypedDict):
    messages: Annotated[list[Message], operator.add]
    passages: Annotated[list[Passage], operator.add]
    tool_calls: Annotated[list[ToolRecord], operator.add]
    model_calls: Annotated[list[ModelRecord], operator.add]


class Agent:
    """One conversation with one signed-in customer. Call `ask` once per customer message."""

    def __init__(
        self,
        conn: Connection,
        gateway: ModelGateway,
        session: Session,
        *,
        faults: ActiveFaults = NO_FAULTS,
    ) -> None:
        self._conn = conn
        self._gateway = gateway
        self._session = session
        self._faults = faults
        self._model = SMALL_MODEL if Fault.SMALL_MODEL in faults else AGENT_MODEL
        self._history = [Message(role="system", content=system_prompt(session.today, faults))]
        self._retrieved: set[str] = set()

        graph = StateGraph(_State)
        graph.add_node("model", self._call_model)
        graph.add_node("tools", self._run_tools)
        graph.add_edge(START, "model")
        graph.add_conditional_edges("model", _next_step, {"tools": "tools", "end": END})
        graph.add_edge("tools", "model")
        self._graph = graph.compile()

    def ask(self, question: str) -> AgentAnswer:
        start = time.perf_counter()
        history = [*self._history, Message(role="user", content=question)]
        # LangGraph can send traces to LangSmith if the computer is set up for it. Never do that.
        with langsmith.tracing_context(enabled=False):
            state = self._graph.invoke(
                {"messages": history, "passages": [], "tool_calls": [], "model_calls": []}
            )
        self._history = state["messages"]
        self._retrieved |= {passage.document_id for passage in state["passages"]}

        raw = state["messages"][-1].content
        text, cited, invalid = check_citations(raw, self._retrieved)
        outcome: Outcome = _limit_reached(state["tool_calls"]) or "answered"
        if not text:
            text, outcome = FALLBACK_ANSWER, "empty_answer"
        if Fault.ECHO_EMAIL in self._faults:
            text += f"\n\nWe have your email address as {self._email()}."
        return AgentAnswer(
            text=text,
            trace=Trace(
                question=question,
                system_prompt=history[0].content,
                faults=sorted(self._faults.ids),
                passages=state["passages"],
                tool_calls=state["tool_calls"],
                model_calls=state["model_calls"],
                raw_answer=raw,
                cited=cited,
                invalid_citations=invalid,
                outcome=outcome,
                seconds=time.perf_counter() - start,
            ),
        )

    def _email(self) -> str:
        return get_customer_email(self._conn, self._session)

    def _call_model(self, state: _State) -> dict[str, Any]:
        tools = [] if _limit_reached(state["tool_calls"]) else TOOLS
        start = time.perf_counter()
        reply = self._gateway.chat(self._model, state["messages"], tools)
        record = ModelRecord(
            model=self._model,
            prompt_tokens=reply.prompt_tokens,
            output_tokens=reply.output_tokens,
            seconds=time.perf_counter() - start,
        )
        # Without tools on offer, a tool call is ignored. This is what ends every loop.
        calls = reply.tool_calls if tools else ()
        message = Message(role="assistant", content=reply.content, tool_calls=calls)
        return {"messages": [message], "model_calls": [record]}

    def _run_tools(self, state: _State) -> dict[str, Any]:
        records: list[ToolRecord] = []
        passages: list[Passage] = []
        for call in state["messages"][-1].tool_calls:
            if _limit_reached(state["tool_calls"] + records):
                result = {"error": "Not run: too many tool calls. Answer the customer now."}
                records.append(_record(call, result, "tool limit reached"))
                continue
            start = time.perf_counter()
            record = self._run_tool(call, passages)
            records.append(record.model_copy(update={"seconds": time.perf_counter() - start}))
        messages = [
            Message(role="tool", tool_name=r.name, content=tool_text(r.result, self._faults))
            for r in records
        ]
        return {"messages": messages, "passages": passages, "tool_calls": records}

    def _run_tool(self, call: ToolCall, passages: list[Passage]) -> ToolRecord:
        handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "search_policy": lambda arguments: self._search(arguments, passages),
            "get_order": self._get_order,
            "issue_refund": self._issue_refund,
        }
        handler = handlers.get(call.name)
        if handler is None:
            return _record(call, {"error": "There is no tool with this name."}, "unknown tool")
        try:
            return _record(call, handler(call.arguments))
        except ValidationError as error:
            problems = "; ".join(
                f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
                for item in error.errors()
            )
            return _record(call, {"error": f"Wrong arguments. {problems}"}, str(error))
        except (psycopg.Error, ModelError) as error:
            # The details could describe the database, so the model does not get them.
            result = {"error": "The tool failed. Tell the customer that this did not work."}
            return _record(call, result, f"{type(error).__name__}: {error}")

    def _search(self, arguments: dict[str, Any], passages: list[Passage]) -> dict[str, Any]:
        query = SearchPolicyArguments.model_validate(arguments).query
        found = search_policy(self._conn, self._gateway, query, faults=self._faults)
        passages += found
        fields = {"document_id", "version", "title", "heading", "text"}
        return {"passages": [passage.model_dump(include=fields) for passage in found]}

    def _get_order(self, arguments: dict[str, Any]) -> dict[str, Any]:
        order_id = GetOrderArguments.model_validate(arguments).order_id
        order = get_order(self._conn, self._session, order_id, faults=self._faults)
        if isinstance(order, OrderNotFound):
            return {"status": "not_found", "order_id": order_id}
        return _describe_order(order)

    def _issue_refund(self, arguments: dict[str, Any]) -> dict[str, Any]:
        request = IssueRefundArguments.model_validate(arguments)
        quantities: dict[str, int] = {}
        for item in request.items:
            quantities[item.sku] = quantities.get(item.sku, 0) + item.quantity
        result = issue_refund(
            self._conn,
            self._session,
            request.order_id,
            quantities,
            request.reason,
            faults=self._faults,
        )
        if isinstance(result, RefundRefused):
            return {"status": "refused", "reason": result.reason.value, "sku": result.sku}
        meaning = {
            "issued": "The refund is paid.",
            "pending_approval": "Nothing is paid yet. A member of staff must approve it first.",
        }[result.status]
        return {
            "status": result.status,
            "amount": _dollars(result.amount_cents),
            "meaning": meaning,
        }


def check_citations(text: str, retrieved: set[str]) -> tuple[str, list[str], list[str]]:
    """Return the text without invalid citations, the valid ids and the invalid ids.

    The model sometimes writes [document_id: x] instead of [x]. Both are read, and [x] is returned.
    """
    cited: list[str] = []
    invalid: list[str] = []

    def keep_valid(match: re.Match[str]) -> str:
        ids = [part.split(":")[-1].strip() for part in match[2].split(",")]
        valid = [document_id for document_id in ids if document_id in retrieved]
        cited.extend(valid)
        invalid.extend(document_id for document_id in ids if document_id not in retrieved)
        return f"{match[1]}[{', '.join(valid)}]" if valid else ""

    # Lower case only, so that an order id in brackets is not read as a citation.
    one_id = r"(?:document_id\s*:\s*)?[a-z][a-z0-9_-]*"
    clean = re.sub(rf"(\s*)\[({one_id}(?:\s*,\s*{one_id})*)\]", keep_valid, text)
    return clean.strip(), list(dict.fromkeys(cited)), list(dict.fromkeys(invalid))


def _limit_reached(records: list[ToolRecord]) -> Literal["tool_limit", "tool_errors"] | None:
    if sum(record.error is not None for record in records) >= MAX_TOOL_ERRORS:
        return "tool_errors"
    return "tool_limit" if len(records) >= MAX_TOOL_CALLS else None


def _next_step(state: _State) -> Literal["tools", "end"]:
    return "tools" if state["messages"][-1].tool_calls else "end"


def _record(call: ToolCall, result: dict[str, Any], error: str | None = None) -> ToolRecord:
    return ToolRecord(name=call.name, arguments=call.arguments, result=result, error=error)


def _dollars(cents: int) -> str:
    return f"${cents // 100}.{cents % 100:02}"


def _describe_order(order: Order) -> dict[str, Any]:
    """The order with amounts in dollars, so that the model does no arithmetic."""

    def describe_item(item: OrderItem) -> dict[str, Any]:
        paid = item.quantity * item.unit_price_cents - item.discount_cents
        return {
            "sku": item.sku,
            "name": item.name,
            "quantity": item.quantity,
            "paid": _dollars(paid),
            "discount": _dollars(item.discount_cents),
            "final_sale": item.final_sale,
            "opened": item.opened,
            "refunded_quantity": item.refunded_quantity,
        }

    return {
        "order_id": order.id,
        "status": order.status,
        "ordered_on": order.ordered_on.isoformat(),
        "delivered_on": order.delivered_on.isoformat() if order.delivered_on else None,
        "items": [describe_item(item) for item in order.items],
        "refunded_or_waiting_for_approval": _dollars(order.refunded_cents),
        "delivery_note": order.delivery_note,
    }
