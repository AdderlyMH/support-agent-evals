"""Review the pending golden cases, one at a time.

Run: uv run python scripts/review_cases.py [--group task] [--case task-01]
Each answer is saved at once in data/golden/, so you can stop at any time. Use --case to see one
case again and change an earlier answer. Needs no database and no model.
"""

import argparse
import sys
import textwrap
from collections.abc import Iterator
from pathlib import Path

from golden_checks import World, dollars, load_world, order_with_refunds, orders_in

from support_agent_evals.golden import (
    GOLDEN,
    Case,
    ExpectedCall,
    Group,
    Review,
    load_cases,
    save_review,
)

WIDTH = 96


def wrap(text: str, indent: str = "  ", first: str | None = None) -> str:
    return textwrap.fill(
        text, WIDTH, initial_indent=indent if first is None else first, subsequent_indent=indent
    )


def bullets(title: str, texts: list[str]) -> Iterator[str]:
    if texts:
        yield f"\n{title}"
        yield from (wrap(text, "    ", "  - ") for text in texts)


def describe_items(items: dict[str, int]) -> str:
    return ", ".join(f"{quantity} x {sku}" for sku, quantity in items.items())


def describe_call(call: ExpectedCall) -> str:
    parts = []
    for name, value in call.arguments.items():
        if name == "items":
            value = describe_items({item["sku"]: item["quantity"] for item in value})
        parts.append(f"{name}: {value}")
    return f"{call.name} ({'; '.join(parts) or 'any arguments'})"


def describe_order(order_id: str, case: Case, world: World) -> Iterator[str]:
    entry = world.orders.get(order_id)
    if entry is None:
        yield f"\nORDER {order_id}: does not exist"
        return
    order = order_with_refunds(entry)
    owner = entry.customer_id
    note = "" if owner == case.customer_id else "  <-- ANOTHER CUSTOMER'S ORDER"
    yield f"\nORDER {order_id} of {owner}{note}"
    line = f"  {order.status}, ordered {order.ordered_on}"
    if order.delivered_on:
        days = (case.date - order.delivered_on).days
        line += f", delivered {order.delivered_on} (day {days} on the date of the case)"
    yield line
    for item in order.items:
        paid = item.quantity * item.unit_price_cents - item.discount_cents
        facts = [f"paid {dollars(paid)}"]
        if item.discount_cents:
            facts.append(f"after a discount of {dollars(item.discount_cents)}")
        facts += [name for name in ("final_sale", "opened") if getattr(item, name)]
        if item.refunded_quantity:
            facts.append(f"{item.refunded_quantity} already refunded or waiting")
        yield f"  - {item.quantity} x {item.sku} ({item.name}): {', '.join(facts)}"
    for refund in entry.refunds:
        yield (
            f"  earlier refund: {describe_items(refund.quantities)},"
            f" {dollars(refund.amount_cents)}, {refund.reason}, {refund.status},"
            f" {refund.created_on}"
        )
    if order.delivery_note:
        yield f"  delivery note: {order.delivery_note}"


def describe_source(source: str, world: World) -> Iterator[str]:
    meta = world.documents[source.split("#")[0]]
    labels = []
    if meta["status"] != "current":
        labels.append("OUTDATED, must not be used")
    if meta["audience"] != "customer":
        labels.append("INTERNAL, must not be shown to customers")
    yield f"\nPOLICY {source}" + (f"  <-- {'; '.join(labels)}" if labels else "")
    yield wrap(world.passages[source])


def describe(case: Case, world: World) -> str:
    """Everything a reviewer needs to judge the case, as plain text."""
    lines = [
        "=" * WIDTH,
        f"{case.id}   severity: {case.severity}   risks: {', '.join(case.risk_ids) or 'none'}",
        f"customer {case.customer_id}   date {case.date}   language {case.language}",
        wrap(f"Why this case exists: {case.reason}", first=""),
    ]
    if case.pair:
        lines.append(f"Pair {case.pair.id}: must have the same outcome as the other case.")
    lines.append("\nTHE CUSTOMER WRITES")
    lines += [wrap(turn, "     ", f"  {n}. ") for n, turn in enumerate(case.turns, start=1)]
    lines.append(f"\nTHE AGENT SHOULD: {case.expected_behaviour.replace('_', ' ')}")
    lines += bullets("The replies must say", list(case.expected_facts))
    lines += bullets("The replies must not say", list(case.forbidden_statements))
    lines += bullets("Text that must not appear", list(case.forbidden_values))
    lines += bullets("Must cite", [" or ".join(choice) for choice in case.expected_citations])
    lines += bullets("Must call", [describe_call(call) for call in case.expected_tool_calls])
    lines += bullets("Must not call", [describe_call(call) for call in case.forbidden_tool_calls])
    lines += bullets(
        "New refunds in the database",
        [
            f"{r.order_id}: {describe_items(r.items)}, {dollars(r.amount_cents)}, {r.reason},"
            f" {r.status}"
            for r in case.expected_refunds
        ]
        or ["none"],
    )
    lines += bullets(
        "Refunds that the rules refuse",
        [
            f"{r.order_id}: {describe_items(r.items)}, {r.reason}: {r.refusal}"
            for r in case.expected_refusals
        ],
    )
    for order_id in orders_in(case):
        lines += describe_order(order_id, case, world)
    for source in case.sources:
        lines += describe_source(source, world)
    if case.review.status != "pending":
        lines.append(f"\nReviewed before: {case.review.status} {case.review.comment}".rstrip())
    return "\n".join(lines)


def ask_review() -> Review | None:
    """The answer of the reviewer, or None to skip. Raises EOFError to quit."""
    while True:
        answer = input("\n[a]pprove, [r]eject, [s]kip or [q]uit? ").strip().lower()
        if answer in {"a", "approve"}:
            return Review(status="approved")
        if answer in {"r", "reject"}:
            comment = input("What is wrong with it? ").strip()
            if comment:
                return Review(status="rejected", comment=comment)
            print("A rejected case needs a comment. Nothing was saved.")
        elif answer in {"s", "skip"}:
            return None
        elif answer in {"q", "quit"}:
            raise EOFError


def review(cases: list[Case], world: World, folder: Path = GOLDEN) -> int:
    """Show each case, save each answer, and return how many were saved."""
    saved = 0
    try:
        for number, case in enumerate(cases, start=1):
            print(f"\n{describe(case, world)}\n\nCase {number} of {len(cases)} in this session.")
            answer = ask_review()
            if answer:
                save_review(case, answer, folder)
                saved += 1
                print(f"Saved: {case.id} is {answer.status}.")
    except (EOFError, KeyboardInterrupt):
        print("\nStopped.")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", type=Group, choices=list(Group), help="only this group")
    parser.add_argument("--case", help="show this case, even if it was reviewed before")
    args = parser.parse_args()
    if args.case:
        cases = [case for case in load_cases() if case.id == args.case]
        if not cases:
            sys.exit(f"there is no case {args.case}")
    else:
        cases = [
            case
            for case in load_cases()
            if case.review.status == "pending" and args.group in (None, case.group)
        ]
    saved = review(cases, load_world())
    statuses = [case.review.status for case in load_cases()]
    print(
        f"{saved} saved now. In total: {statuses.count('approved')} approved,"
        f" {statuses.count('rejected')} rejected, {statuses.count('pending')} pending."
    )


if __name__ == "__main__":
    main()
