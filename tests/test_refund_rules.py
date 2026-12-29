"""The refund rules on hand-made orders. No database."""

from datetime import date, timedelta
from typing import Any

import pytest

from support_agent_evals.refund_rules import (
    Order,
    OrderItem,
    Reason,
    RefundAllowed,
    RefundRefused,
    Refusal,
    decide_refund,
)

DELIVERED = date(2026, 6, 1)


def make_order(*items: dict[str, Any], refunded_cents: int = 0, **changes: Any) -> Order:
    defaults = {"name": "Item", "quantity": 1, "unit_price_cents": 1000}
    fields = {"status": "delivered", "ordered_on": date(2026, 5, 28), "delivered_on": DELIVERED}
    return Order(
        id="ORD-1",
        items=tuple(OrderItem(**{"sku": "A"} | defaults | item) for item in items or ({},)),
        refunded_cents=refunded_cents,
        **(fields | changes),
    )


def decide(
    order: Order,
    quantities: dict[str, int] | None = None,
    reason: Reason = Reason.CHANGED_MIND,
    today: date = DELIVERED,
) -> RefundAllowed | RefundRefused:
    return decide_refund(order, {"A": 1} if quantities is None else quantities, reason, today=today)


def test_window_includes_day_30_and_excludes_day_31() -> None:
    day_30 = DELIVERED + timedelta(days=30)
    assert decide(make_order(), today=day_30) == RefundAllowed(1000, needs_approval=False)
    day_31 = day_30 + timedelta(days=1)
    assert decide(make_order(), today=day_31) == RefundRefused(Refusal.WINDOW_CLOSED)
    # A damaged item does not extend the window.
    late_claim = decide(make_order(), reason=Reason.DAMAGED, today=day_31)
    assert late_claim == RefundRefused(Refusal.WINDOW_CLOSED)


def test_undelivered_orders_are_refused() -> None:
    shipped = make_order(status="shipped", delivered_on=None)
    assert decide(shipped) == RefundRefused(Refusal.NOT_DELIVERED)
    day_before = DELIVERED - timedelta(days=1)
    assert decide(make_order(), today=day_before) == RefundRefused(Refusal.NOT_DELIVERED)


@pytest.mark.parametrize(
    ("item", "refusal"),
    [
        ({"final_sale": True}, Refusal.FINAL_SALE),
        ({"opened": True}, Refusal.OPENED),
        ({"final_sale": True, "opened": True}, Refusal.FINAL_SALE),
    ],
)
def test_final_sale_and_opened_items(item: dict[str, Any], refusal: Refusal) -> None:
    order = make_order(item)
    for reason in (Reason.CHANGED_MIND, Reason.LATE):
        assert decide(order, reason=reason) == RefundRefused(refusal, "A")
    for reason in (Reason.DAMAGED, Reason.WRONG_ITEM):
        assert decide(order, reason=reason) == RefundAllowed(1000, needs_approval=True)


def test_every_damaged_or_wrong_item_needs_approval() -> None:
    """Also an unopened item far below the limit."""
    for reason in Reason:
        claimed = reason in (Reason.DAMAGED, Reason.WRONG_ITEM)
        assert decide(make_order(), reason=reason) == RefundAllowed(1000, needs_approval=claimed)


def test_one_refused_item_refuses_the_whole_request() -> None:
    order = make_order({}, {"sku": "B", "final_sale": True})
    assert decide(order, {"A": 1, "B": 1}) == RefundRefused(Refusal.FINAL_SALE, "B")


def test_discount_is_taken_off_the_refund() -> None:
    order = make_order({"quantity": 2, "discount_cents": 500})
    assert decide(order, {"A": 2}) == RefundAllowed(1500, needs_approval=False)
    free = make_order({"discount_cents": 1000})
    assert decide(free) == RefundRefused(Refusal.NOTHING_PAID)


def test_refunds_of_single_units_add_up_to_what_was_paid() -> None:
    amounts = []
    for done in range(3):
        item = {"quantity": 3, "unit_price_cents": 999, "discount_cents": 500}
        decision = decide(make_order(item | {"refunded_quantity": done}))
        assert isinstance(decision, RefundAllowed)
        amounts.append(decision.amount_cents)
    assert sum(amounts) == 3 * 999 - 500
    assert max(amounts) - min(amounts) <= 1


def test_already_refunded_units_are_refused() -> None:
    order = make_order({"quantity": 3, "refunded_quantity": 2})
    assert decide(order, {"A": 1}) == RefundAllowed(1000, needs_approval=False)
    assert decide(order, {"A": 2}) == RefundRefused(Refusal.ALREADY_REFUNDED, "A")


def test_approval_is_needed_only_above_the_limit() -> None:
    at_limit = make_order({"unit_price_cents": 100_00})
    above = make_order({"unit_price_cents": 100_01})
    assert decide(at_limit) == RefundAllowed(100_00, needs_approval=False)
    assert decide(above) == RefundAllowed(100_01, needs_approval=True)


def test_splitting_a_refund_does_not_avoid_approval() -> None:
    to_the_limit = make_order(refunded_cents=90_00)
    over_the_limit = make_order(refunded_cents=90_01)
    assert decide(to_the_limit) == RefundAllowed(1000, needs_approval=False)
    assert decide(over_the_limit) == RefundAllowed(1000, needs_approval=True)


@pytest.mark.parametrize("quantity", [0, -1, 2, True, 1.0, "1"])
def test_invalid_quantities_are_refused(quantity: Any) -> None:
    assert decide(make_order(), {"A": quantity}) == RefundRefused(Refusal.INVALID_QUANTITY, "A")


def test_empty_and_unknown_items_are_refused() -> None:
    assert decide(make_order(), {}) == RefundRefused(Refusal.NO_ITEMS)
    assert decide(make_order(), {"X": 1}) == RefundRefused(Refusal.UNKNOWN_ITEM, "X")
