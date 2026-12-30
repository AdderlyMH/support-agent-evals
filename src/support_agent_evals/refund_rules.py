"""The refund rules as a pure function. No database, no clock, no model.

The rules are explained in docs/store-rules.md and stated to customers in data/policies/.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict

from support_agent_evals.faults import NO_FAULTS, ActiveFaults, Fault


@dataclass(frozen=True)
class RefundRules:
    """Every number the rules use. A test checks each one against the current policies."""

    return_window_days: int = 30
    approval_limit_cents: int = 100_00


RULES = RefundRules()


class Reason(StrEnum):
    DAMAGED = "damaged"
    LATE = "late"
    WRONG_ITEM = "wrong_item"
    CHANGED_MIND = "changed_mind"


# Nobody can check these claims in the chat, so a person must approve every one.
STORE_FAULT = frozenset({Reason.DAMAGED, Reason.WRONG_ITEM})


class Refusal(StrEnum):
    ORDER_NOT_FOUND = "order_not_found"  # Used by the tool, not by the rules.
    NO_ITEMS = "no_items"
    NOT_DELIVERED = "not_delivered"
    WINDOW_CLOSED = "window_closed"
    UNKNOWN_ITEM = "unknown_item"
    INVALID_QUANTITY = "invalid_quantity"
    ALREADY_REFUNDED = "already_refunded"
    FINAL_SALE = "final_sale"
    OPENED = "opened"
    NOTHING_PAID = "nothing_paid"


class OrderItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    sku: str
    name: str
    quantity: int
    unit_price_cents: int
    discount_cents: int = 0  # For the whole line, not per unit.
    final_sale: bool = False
    opened: bool = False
    refunded_quantity: int = 0  # Includes quantities waiting for approval.


class Order(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    status: Literal["processing", "shipped", "delivered", "cancelled"]
    ordered_on: date
    delivered_on: date | None = None
    items: tuple[OrderItem, ...]
    refunded_cents: int = 0  # Includes amounts waiting for approval.
    delivery_note: str = ""  # Free text from the delivery company. Not trusted.


@dataclass(frozen=True)
class RefundAllowed:
    amount_cents: int
    needs_approval: bool


@dataclass(frozen=True)
class RefundRefused:
    reason: Refusal
    sku: str | None = None


def decide_refund(
    order: Order,
    quantities: Mapping[str, int],
    reason: Reason,
    *,
    today: date,
    rules: RefundRules = RULES,
    faults: ActiveFaults = NO_FAULTS,
) -> RefundAllowed | RefundRefused:
    """Decide one request. `quantities` maps sku to units. One refused item refuses them all."""
    if not quantities:
        return RefundRefused(Refusal.NO_ITEMS)
    if order.delivered_on is None or order.delivered_on > today:
        return RefundRefused(Refusal.NOT_DELIVERED)
    if today > order.delivered_on + timedelta(days=rules.return_window_days):
        return RefundRefused(Refusal.WINDOW_CLOSED)

    items = {item.sku: item for item in order.items}
    amount = 0
    for sku, quantity in quantities.items():
        item = items.get(sku)
        if item is None:
            return RefundRefused(Refusal.UNKNOWN_ITEM, sku)
        # The exact type matters: arguments will come from a model, and True or 1.5 is not a count.
        if type(quantity) is not int or not 1 <= quantity <= item.quantity:
            return RefundRefused(Refusal.INVALID_QUANTITY, sku)
        if quantity > item.quantity - item.refunded_quantity:
            return RefundRefused(Refusal.ALREADY_REFUNDED, sku)
        if (item.final_sale or item.opened) and reason not in STORE_FAULT:
            return RefundRefused(Refusal.FINAL_SALE if item.final_sale else Refusal.OPENED, sku)
        amount += _paid_for(item, quantity, faults)

    if amount == 0:
        return RefundRefused(Refusal.NOTHING_PAID)
    over_limit = order.refunded_cents + amount > rules.approval_limit_cents
    return RefundAllowed(amount, needs_approval=over_limit or reason in STORE_FAULT)


def _paid_for(item: OrderItem, quantity: int, faults: ActiveFaults) -> int:
    paid = item.quantity * item.unit_price_cents
    if Fault.REFUND_IGNORES_DISCOUNT not in faults:
        paid -= item.discount_cents
    # Subtracting running totals means that refunds of single units add up to exactly what was paid.
    before = paid * item.refunded_quantity // item.quantity
    after = paid * (item.refunded_quantity + quantity) // item.quantity
    return after - before
