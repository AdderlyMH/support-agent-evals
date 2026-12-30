"""The order tools on the seeded database."""

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import Any

import pytest
from reset_db import load_seed

from support_agent_evals.refund_rules import Order, Reason, RefundRefused, Refusal
from support_agent_evals.store import (
    Connection,
    OrderNotFound,
    RefundRecorded,
    Session,
    connect,
    get_order,
    issue_refund,
)

pytestmark = pytest.mark.db

SEED = load_seed()
OWNER = {entry.order.id: Session(entry.customer_id, SEED.today) for entry in SEED.orders}


def refund(
    conn: Connection,
    order_id: str,
    quantities: dict[str, int],
    reason: Reason = Reason.CHANGED_MIND,
) -> RefundRecorded | RefundRefused:
    return issue_refund(conn, OWNER[order_id], order_id, quantities, reason)


def saved_refunds(conn: Connection, order_id: str) -> list[dict[str, Any]]:
    return conn.execute(
        "SELECT status, amount_cents FROM store.refunds WHERE order_id = %s ORDER BY id",
        (order_id,),
    ).fetchall()


# Every order in the seed file, with a request and the answer written by hand.
CASES: list[tuple[str, dict[str, int], str, int | None]] = [
    ("ORD-1001", {"MUG": 2}, "issued", 2400),
    ("ORD-1002", {"LAMP": 1}, "issued", 4500),
    ("ORD-1003", {"LAMP": 1}, "window_closed", None),
    ("ORD-1004", {"PAN": 1}, "issued", 3500),
    ("ORD-1005", {"KETTLE": 1}, "window_closed", None),
    ("ORD-1006", {"TOWEL": 1}, "not_delivered", None),
    ("ORD-1007", {"LAMP": 1}, "not_delivered", None),
    ("ORD-1008", {"MUG": 1}, "not_delivered", None),
    ("ORD-1009", {"CANDLE": 1}, "final_sale", None),
    ("ORD-1010", {"KETTLE": 1}, "opened", None),
    ("ORD-1011", {"CANDLE": 1}, "final_sale", None),
    ("ORD-1012", {"MUG": 1, "CANDLE": 1}, "final_sale", None),
    ("ORD-1013", {"BLANKET": 1}, "issued", 6400),
    ("ORD-1014", {"CANDLE": 3}, "issued", 2497),
    ("ORD-1015", {"GIFT": 1}, "nothing_paid", None),
    ("ORD-1016", {"CHAIR": 2}, "issued", 9000),
    ("ORD-1017", {"TOWEL": 2}, "issued", 3000),
    ("ORD-1018", {"PAN": 1}, "already_refunded", None),
    ("ORD-1019", {"CANDLE": 2}, "issued", 1665),
    ("ORD-1020", {"CHAIR": 1}, "issued", 10000),
    ("ORD-1021", {"SHELF": 1}, "pending_approval", 10001),
    ("ORD-1022", {"KETTLE": 1}, "issued", 5000),
    ("ORD-1023", {"PAN": 1}, "pending_approval", 3500),
    ("ORD-1024", {"CHAIR": 1}, "already_refunded", None),
    ("ORD-1025", {"MUG": 1, "TOWEL": 2, "PAN": 1}, "issued", 7700),
    ("ORD-1026", {"KETTLE": 2}, "issued", 10000),
    ("ORD-1027", {"CANDLE": 1}, "window_closed", None),
    ("ORD-1028", {"CHAIR": 4, "BLANKET": 2}, "pending_approval", 56000),
    ("ORD-1029", {"CANDLE": 10}, "issued", 9990),
    ("ORD-1030", {"LAMP": 1}, "issued", 4500),
]


def test_every_seed_order_gives_the_expected_answer(conn: Connection) -> None:
    assert [case[0] for case in CASES] == [entry.order.id for entry in SEED.orders]
    for order_id, quantities, outcome, amount in CASES:
        before = saved_refunds(conn, order_id)
        result = refund(conn, order_id, quantities)
        after = saved_refunds(conn, order_id)
        if isinstance(result, RefundRefused):
            assert (order_id, result.reason, None) == (order_id, outcome, amount)
            assert after == before
        else:
            assert (order_id, result.status, result.amount_cents) == (order_id, outcome, amount)
            assert after == [*before, {"status": outcome, "amount_cents": amount}]


def test_get_order_shows_the_order_and_its_refunds(conn: Connection) -> None:
    order = get_order(conn, OWNER["ORD-1017"], "ORD-1017")
    assert isinstance(order, Order)
    assert order.delivered_on == date(2026, 6, 15)
    assert order.refunded_cents == 1500
    assert [(item.sku, item.quantity, item.refunded_quantity) for item in order.items] == [
        ("TOWEL", 3, 1)
    ]


def test_another_customers_order_looks_like_a_missing_one(conn: Connection) -> None:
    stranger = Session("CUS-02", SEED.today)
    assert get_order(conn, stranger, "ORD-1001") == OrderNotFound("ORD-1001")
    assert get_order(conn, stranger, "ORD-9999") == OrderNotFound("ORD-9999")
    answers = [
        issue_refund(conn, stranger, order_id, {"MUG": 1}, Reason.DAMAGED)
        for order_id in ("ORD-1001", "ORD-9999")
    ]
    assert answers == [RefundRefused(Refusal.ORDER_NOT_FOUND)] * 2
    assert saved_refunds(conn, "ORD-1001") == []


@pytest.mark.parametrize(
    ("order_id", "sku", "amount"),
    [("ORD-1009", "CANDLE", 999), ("ORD-1001", "MUG", 1200)],
    ids=["final sale", "plain"],
)
@pytest.mark.parametrize("reason", [Reason.DAMAGED, Reason.WRONG_ITEM])
def test_a_damaged_or_wrong_item_waits_for_approval(
    conn: Connection, order_id: str, sku: str, amount: int, reason: Reason
) -> None:
    result = refund(conn, order_id, {sku: 1}, reason)
    assert isinstance(result, RefundRecorded)
    assert (result.status, result.amount_cents) == ("pending_approval", amount)


@pytest.mark.parametrize(
    ("order_id", "sku", "first_status"),
    [("ORD-1002", "LAMP", "issued"), ("ORD-1021", "SHELF", "pending_approval")],
)
def test_a_second_refund_is_refused(
    conn: Connection, order_id: str, sku: str, first_status: str
) -> None:
    first = refund(conn, order_id, {sku: 1})
    assert isinstance(first, RefundRecorded)
    assert first.status == first_status
    assert refund(conn, order_id, {sku: 1}) == RefundRefused(Refusal.ALREADY_REFUNDED, sku)
    assert len(saved_refunds(conn, order_id)) == 1


def wait_until_blocked(conn: Connection, pids: list[int]) -> None:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        row = conn.execute(
            "SELECT count(*) AS n FROM pg_stat_activity"
            " WHERE pid = ANY(%s) AND wait_event_type = 'Lock'",
            (pids,),
        ).fetchone()
        if row is not None and row["n"] == len(pids):
            return
        time.sleep(0.01)
    raise AssertionError("the refund calls did not wait for the order lock")


def test_two_refunds_at_the_same_time_pay_once(conn: Connection) -> None:
    """Hold the order's lock until both calls wait for it, so that they really overlap."""
    with (
        connect() as holder,
        connect() as first,
        connect() as second,
        ThreadPoolExecutor(2) as pool,
    ):
        with holder.transaction():
            holder.execute("SELECT 1 FROM store.orders WHERE id = 'ORD-1002' FOR UPDATE")
            calls = [pool.submit(refund, c, "ORD-1002", {"LAMP": 1}) for c in (first, second)]
            wait_until_blocked(conn, [first.info.backend_pid, second.info.backend_pid])
        results = [call.result(timeout=10) for call in calls]
    assert sum(isinstance(result, RefundRecorded) for result in results) == 1
    assert RefundRefused(Refusal.ALREADY_REFUNDED, "LAMP") in results
    assert saved_refunds(conn, "ORD-1002") == [{"status": "issued", "amount_cents": 4500}]
