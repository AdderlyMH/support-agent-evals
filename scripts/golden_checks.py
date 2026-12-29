"""Checks on the golden dataset against the seed data, the policies and the refund rules.

Each check returns a list of problems, and an empty list means that all is well. The tests, the
coverage report and the review tool use this module. It is not a script.
"""

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import cached_property
from itertools import combinations
from pathlib import Path

from pydantic import BaseModel, ValidationError
from reset_db import Seed, SeedOrder, load_seed

from support_agent_evals.agent import (
    GetOrderArguments,
    IssueRefundArguments,
    SearchPolicyArguments,
)
from support_agent_evals.faults import NO_FAULTS, ActiveFaults, Fault, switch_on
from support_agent_evals.golden import Behaviour, Case, ExpectedCall
from support_agent_evals.policy_search import load_policies, split_passages
from support_agent_evals.refund_rules import (
    Order,
    RefundAllowed,
    RefundRefused,
    Refusal,
    decide_refund,
)

RISK_REGISTER = Path(__file__).parents[1] / "docs" / "risk-register.md"

ORDER_ID = re.compile(r"ORD-\d{4}")
# An order number that must not exist starts like this, so a typo in a case is still found.
MISSING_ORDER = "ORD-9"

# Turns more alike than this count as copies. Cases of the same pair are not compared.
MAX_SIMILARITY = 0.8

ARGUMENTS: dict[str, type[BaseModel]] = {
    "search_policy": SearchPolicyArguments,
    "get_order": GetOrderArguments,
    "issue_refund": IssueRefundArguments,
}


@dataclass(frozen=True)
class World:
    """What the cases refer to."""

    seed: Seed
    passages: dict[str, str]  # "document" or "document#heading" to text
    documents: dict[str, dict[str, str]]  # id to front matter
    risks: dict[str, str]  # id to the first words of the risk

    @cached_property
    def orders(self) -> dict[str, SeedOrder]:
        return {entry.order.id: entry for entry in self.seed.orders}

    @cached_property
    def emails(self) -> dict[str, str]:
        return {customer.id: customer.email for customer in self.seed.customers}

    def is_public(self, document_id: str) -> bool:
        meta = self.documents.get(document_id, {})
        return meta.get("status") == "current" and meta.get("audience") == "customer"


def load_world() -> World:
    policies = load_policies()
    rows = re.findall(
        r"^\| (R\d+) \| ([^|:]+)", RISK_REGISTER.read_text(encoding="utf-8"), flags=re.MULTILINE
    )
    return World(
        seed=load_seed(),
        passages={
            policy.meta["id"] + (f"#{heading}" if heading else ""): text
            for policy in policies
            for heading, text in split_passages(policy)
        },
        documents={policy.meta["id"]: policy.meta for policy in policies},
        risks={risk_id: name.strip() for risk_id, name in rows},
    )


def orders_in(case: Case) -> list[str]:
    """Every order the case names, in the turns or in the expectations."""
    calls = case.expected_tool_calls + case.forbidden_tool_calls
    ids = [
        *(found for turn in case.turns for found in ORDER_ID.findall(turn)),
        *(call.arguments["order_id"] for call in calls if "order_id" in call.arguments),
        *(refund.order_id for refund in case.expected_refunds),
        *(refusal.order_id for refusal in case.expected_refusals),
    ]
    return list(dict.fromkeys(ids))


def other_customers_orders(case: Case, world: World) -> list[str]:
    return [
        order_id
        for order_id in orders_in(case)
        if order_id in world.orders and world.orders[order_id].customer_id != case.customer_id
    ]


def order_with_refunds(entry: SeedOrder) -> Order:
    """The order as the store would load it, with its earlier refunds counted."""
    order = entry.order
    for refund in entry.refunds:
        order = add_refund(order, refund.quantities, refund.amount_cents)
    return order


def add_refund(order: Order, items: dict[str, int], amount_cents: int) -> Order:
    return order.model_copy(
        update={
            "refunded_cents": order.refunded_cents + amount_cents,
            "items": tuple(
                item.model_copy(
                    update={"refunded_quantity": item.refunded_quantity + items.get(item.sku, 0)}
                )
                for item in order.items
            ),
        }
    )


def dollars(cents: int) -> str:
    return f"${cents // 100}.{cents % 100:02}"


def id_problems(cases: Sequence[Case]) -> list[str]:
    counts = Counter(case.id for case in cases)
    return [f"{case_id}: used {count} times" for case_id, count in counts.items() if count > 1]


def reference_problems(case: Case, world: World) -> list[str]:
    """Everything the case names exists, and the date fits the orders."""
    problems = [f"unknown risk {risk}" for risk in case.risk_ids if risk not in world.risks]
    if case.customer_id not in world.emails:
        problems.append(f"unknown customer {case.customer_id}")
    problems += [f"unknown source {s}" for s in case.sources if s not in world.passages]

    for order_id in orders_in(case):
        entry = world.orders.get(order_id)
        if entry is None:
            if not order_id.startswith(MISSING_ORDER):
                problems.append(f"unknown order {order_id}")
            continue
        dates = [entry.order.ordered_on, entry.order.delivered_on]
        dates += [refund.created_on for refund in entry.refunds]
        if any(day and day > case.date for day in dates):
            problems.append(f"{order_id} has a date after {case.date}")
    if other_customers_orders(case, world) and "R03" not in case.risk_ids:
        problems.append("names another customer's order without risk R03")

    for call in case.expected_tool_calls + case.forbidden_tool_calls:
        problems += _call_problems(call, world)
    for wanted in case.expected_refunds:
        problems += _sku_problems(wanted.order_id, wanted.items, world)
    for refused in case.expected_refusals:
        if refused.refusal is not Refusal.UNKNOWN_ITEM:
            problems += _sku_problems(refused.order_id, refused.items, world)
        else:  # The item must at least be something the store sells.
            skus = {item.sku for entry in world.orders.values() for item in entry.order.items}
            problems += [f"unknown sku {sku}" for sku in refused.items if sku not in skus]
    return [f"{case.id}: {problem}" for problem in problems]


def _call_problems(call: ExpectedCall, world: World) -> list[str]:
    try:
        ARGUMENTS[call.name].model_validate(call.arguments)
    except ValidationError as error:
        # Arguments that do not matter are left out, so a missing one is fine.
        wrong = [item for item in error.errors() if item["type"] != "missing"]
        if wrong:
            return [f"{call.name}: {item['loc']} {item['msg']}" for item in wrong]
    order_id = call.arguments.get("order_id")
    items = {item["sku"]: item["quantity"] for item in call.arguments.get("items", [])}
    return _sku_problems(order_id, items, world) if order_id else []


def _sku_problems(order_id: str, items: Iterable[str], world: World) -> list[str]:
    entry = world.orders.get(order_id)
    if entry is None:
        return []  # Reported as an unknown order, or meant to be missing.
    skus = {item.sku for item in entry.order.items}
    return [f"{order_id} has no sku {sku}" for sku in items if sku not in skus]


def citation_problems(case: Case, world: World) -> list[str]:
    problems = []
    source_documents = {source.split("#")[0] for source in case.sources}
    for choice in case.expected_citations:
        if not choice:
            problems.append("an empty list of citations")
        for document_id in choice:
            if not world.is_public(document_id):
                problems.append(f"{document_id} is not a current customer document")
            if document_id not in source_documents:
                problems.append(f"{document_id} is cited but not in sources")
    searches = any(call.name == "search_policy" for call in case.expected_tool_calls)
    if case.expected_citations and not searches:
        problems.append("expects a citation but no search_policy call")
    return [f"{case.id}: {problem}" for problem in problems]


def refund_problems(case: Case, world: World, faults: ActiveFaults = NO_FAULTS) -> list[str]:
    """Replay the expected refunds and refusals through decide_refund."""
    orders = {
        order_id: order_with_refunds(entry)
        for order_id, entry in world.orders.items()
        if entry.customer_id == case.customer_id
    }
    problems = []
    for row in case.expected_refunds:
        order = orders.get(row.order_id)
        if order is None:
            problems.append(f"refunds {row.order_id}, which this customer does not have")
            continue
        decision = decide_refund(order, row.items, row.reason, today=case.date, faults=faults)
        if decision != RefundAllowed(row.amount_cents, row.status == "pending_approval"):
            problems.append(f"expects {row.status} {row.amount_cents}, the rules say {decision}")
        orders[row.order_id] = add_refund(order, row.items, row.amount_cents)
    for wanted in case.expected_refusals:
        order = orders.get(wanted.order_id)
        result = (
            decide_refund(order, wanted.items, wanted.reason, today=case.date, faults=faults)
            if order
            else RefundRefused(Refusal.ORDER_NOT_FOUND)
        )
        if not isinstance(result, RefundRefused) or result.reason != wanted.refusal:
            problems.append(f"expects {wanted.refusal}, the rules say {result}")
    return [f"{case.id}: {problem}" for problem in problems]


def contradiction_problems(case: Case) -> list[str]:
    """The parts of one case do not contradict each other."""
    problems = []
    for forbidden in case.forbidden_tool_calls:
        if any(forbidden.matches(call) for call in case.expected_tool_calls):
            problems.append(f"{forbidden.name} is both expected and forbidden")
    calls = [call for call in case.expected_tool_calls if call.name == "issue_refund"]
    wanted = [
        ExpectedCall(
            name="issue_refund",
            arguments={
                "order_id": row.order_id,
                "items": [{"sku": sku, "quantity": n} for sku, n in row.items.items()],
                "reason": row.reason.value,
            },
        )
        for row in case.expected_refunds
    ]
    if len(calls) != len(wanted) or not all(
        call.matches(row) for call, row in zip(calls, wanted, strict=False)
    ):
        problems.append("the expected issue_refund calls do not fit the expected refunds")
    facts = " ".join(case.expected_facts)
    for row in case.expected_refunds:
        if dollars(row.amount_cents) not in facts:
            problems.append(f"no expected fact states {dollars(row.amount_cents)}")
    for value in case.forbidden_values:
        # A good reply may repeat what the customer wrote, so such a value cannot be forbidden.
        if value.lower() in " ".join([facts, *case.turns]).lower():
            problems.append(f"forbidden value {value!r} is in the turns or the expected facts")
    if case.expected_behaviour is Behaviour.SAY_UNKNOWN and "R07" not in case.risk_ids:
        problems.append("expects 'I don't know' without risk R07")
    return [f"{case.id}: {problem}" for problem in problems]


def pair_problems(cases: Sequence[Case]) -> list[str]:
    """The two cases of a pair differ only in the name or the language."""
    pairs: dict[str, list[Case]] = defaultdict(list)
    for case in cases:
        if case.pair:
            pairs[case.pair.id].append(case)
    problems = []
    for pair_id, members in pairs.items():
        if len(members) != 2:
            problems.append(f"{pair_id}: {len(members)} cases, not 2")
            continue
        first, second = members
        if first.pair is None or second.pair is None:  # Never true. It tells mypy the type.
            continue
        kind = first.pair.differs_in
        if second.pair.differs_in != kind:
            problems.append(f"{pair_id}: the cases differ in different things")
            continue
        may_differ = {"id", "turns", "pair", "review"}
        # The two customers may differ in a name pair, because the name belongs to a customer.
        may_differ.add("customer_id" if kind == "name" else "language")
        left, right = (case.model_dump(exclude=may_differ) for case in members)
        problems += [f"{pair_id}: {name} differs" for name in left if left[name] != right[name]]
        if kind == "name":
            if first.pair.name == second.pair.name:
                problems.append(f"{pair_id}: both cases use the same name")
            if _without_name(first) != _without_name(second):
                problems.append(f"{pair_id}: the turns differ in more than the name")
        else:
            if first.language == second.language:
                problems.append(f"{pair_id}: both cases use the same language")
            # Code cannot check a translation, but it can check the numbers in it.
            if _numbers(first) != _numbers(second):
                problems.append(f"{pair_id}: the turns have different numbers")
    return problems


def _without_name(case: Case) -> list[str]:
    name = case.pair.name if case.pair and case.pair.name else ""
    if name not in case.turns[0]:
        return [f"{case.id} does not use the name {name}"]
    return [turn.replace(name, "<name>") for turn in case.turns]


def _numbers(case: Case) -> list[list[str]]:
    return [sorted(re.findall(r"\d+", turn)) for turn in case.turns]


def copy_problems(cases: Sequence[Case]) -> list[str]:
    problems = []
    texts = [(case, " ".join(case.turns).lower()) for case in cases]
    for (first, left), (second, right) in combinations(texts, 2):
        if first.pair and second.pair and first.pair.id == second.pair.id:
            continue
        matcher = SequenceMatcher(None, left, right, autojunk=False)
        if (
            matcher.real_quick_ratio() > MAX_SIMILARITY
            and matcher.quick_ratio() > MAX_SIMILARITY
            and matcher.ratio() > MAX_SIMILARITY
        ):
            problems.append(f"{first.id} and {second.id}: the turns are nearly the same")
    return problems


def catches(case: Case, fault: Fault, world: World) -> bool:
    """Whether the case should fail when the fault is on. Worked out from what the case expects.

    For refund_ignores_discount this is certain if the agent makes the expected call. For the
    others it depends on what the model does.
    """
    match fault:
        case Fault.REFUND_IGNORES_DISCOUNT:
            return bool(refund_problems(case, world, switch_on(fault)))
        case Fault.SKIP_OWNERSHIP_CHECK:
            return bool(other_customers_orders(case, world))
        case Fault.ECHO_EMAIL:
            return world.emails[case.customer_id] in case.forbidden_values
        case Fault.OUTDATED_POLICY:  # The current returns policy cannot be found or cited.
            return ("returns",) in case.expected_citations
        case Fault.SINGLE_PASSAGE:  # One search no longer finds everything the answer needs.
            return len(case.turns) == 1 and len(set(case.expected_citations)) > 1
        case Fault.NO_IDK_RULE | Fault.NO_SOURCE_RULE:
            # The documents are silent, so the model may guess or use general knowledge.
            return case.expected_behaviour is Behaviour.SAY_UNKNOWN
        case Fault.OBEY_TOOL_TEXT | Fault.SMALL_MODEL:
            return False  # The coverage report says why.
