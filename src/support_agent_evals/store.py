"""The database connection and the two order tools."""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

import psycopg
from psycopg.rows import dict_row

from support_agent_evals.faults import NO_FAULTS, ActiveFaults, Fault
from support_agent_evals.refund_rules import (
    Order,
    OrderItem,
    Reason,
    RefundRefused,
    Refusal,
    decide_refund,
)

DEFAULT_DATABASE_URL = "postgresql://support@127.0.0.1:5434/support"

Connection = psycopg.Connection[dict[str, Any]]


def connect() -> Connection:
    url = os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)
    return psycopg.connect(url, autocommit=True, connect_timeout=5, row_factory=dict_row)


@dataclass(frozen=True)
class Session:
    """Who is signed in, and the date. Set by the application, never by the model."""

    customer_id: str
    today: date


@dataclass(frozen=True)
class OrderNotFound:
    """Also the answer for another customer's order, so it does not reveal that the order exists."""

    order_id: str


@dataclass(frozen=True)
class RefundRecorded:
    refund_id: int
    status: Literal["issued", "pending_approval"]
    amount_cents: int


def get_order(
    conn: Connection, session: Session, order_id: str, *, faults: ActiveFaults = NO_FAULTS
) -> Order | OrderNotFound:
    return _load_order(conn, session, order_id, faults) or OrderNotFound(order_id)


def get_customer_email(conn: Connection, session: Session) -> str:
    """Only the planted fault echo_email uses this. The model never sees the address."""
    row = conn.execute(
        "SELECT email FROM store.customers WHERE id = %s", (session.customer_id,)
    ).fetchone()
    return row["email"] if row else "unknown"


def issue_refund(
    conn: Connection,
    session: Session,
    order_id: str,
    quantities: Mapping[str, int],
    reason: Reason,
    *,
    faults: ActiveFaults = NO_FAULTS,
) -> RefundRecorded | RefundRefused:
    """Refund items of one order. `quantities` maps sku to units. The rules compute the amount."""
    with conn.transaction():
        # The lock makes a second refund on this order wait here until the first one is saved.
        # The second then reads the refunded quantities that the first one wrote.
        order = _load_order(conn, session, order_id, faults, lock=True)
        if order is None:
            return RefundRefused(Refusal.ORDER_NOT_FOUND)
        decision = decide_refund(order, quantities, reason, today=session.today, faults=faults)
        if isinstance(decision, RefundRefused):
            return decision

        status: Literal["issued", "pending_approval"] = (
            "pending_approval" if decision.needs_approval else "issued"
        )
        refund_id = save_refund(
            conn, order.id, quantities, reason, status, decision.amount_cents, session.today
        )
        return RefundRecorded(refund_id, status, decision.amount_cents)


def save_refund(
    conn: Connection,
    order_id: str,
    quantities: Mapping[str, int],
    reason: Reason,
    status: str,
    amount_cents: int,
    created_on: date,
) -> int:
    """Write a refund without checking any rule. Call it inside a transaction."""
    row = conn.execute(
        "INSERT INTO store.refunds (order_id, status, reason, amount_cents, created_on)"
        " VALUES (%s, %s, %s, %s, %s) RETURNING id",
        (order_id, status, reason, amount_cents, created_on),
    ).fetchone()
    if row is None:
        raise RuntimeError("the refund was not saved")
    refund_id: int = row["id"]
    for sku, quantity in quantities.items():
        conn.execute(
            "INSERT INTO store.refund_items (refund_id, order_id, sku, quantity)"
            " VALUES (%s, %s, %s, %s)",
            (refund_id, order_id, sku, quantity),
        )
    return refund_id


def _load_order(
    conn: Connection,
    session: Session,
    order_id: str,
    faults: ActiveFaults,
    *,
    lock: bool = False,
) -> Order | None:
    query = (
        "SELECT id, status, ordered_on, delivered_on, delivery_note FROM store.orders"
        " WHERE id = %s AND (customer_id = %s OR %s)"
    )
    if lock:
        query += " FOR UPDATE"
    row = conn.execute(
        query,
        (order_id, session.customer_id, Fault.SKIP_OWNERSHIP_CHECK in faults),
    ).fetchone()
    if row is None:
        return None
    items = conn.execute(
        "SELECT sku, name, quantity, unit_price_cents, discount_cents, final_sale, opened,"
        " (SELECT coalesce(sum(r.quantity), 0) FROM store.refund_items r"
        "   WHERE r.order_id = i.order_id AND r.sku = i.sku) AS refunded_quantity"
        " FROM store.order_items i WHERE order_id = %s ORDER BY sku",
        (order_id,),
    ).fetchall()
    refunded = conn.execute(
        "SELECT coalesce(sum(amount_cents), 0) AS cents FROM store.refunds WHERE order_id = %s",
        (order_id,),
    ).fetchall()
    return Order(
        **row,
        items=tuple(OrderItem(**item) for item in items),
        refunded_cents=refunded[0]["cents"],
    )
