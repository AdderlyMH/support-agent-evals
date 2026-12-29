"""Each planted fault: the normal check passes with it off and fails with it on."""

from datetime import date

import pytest

from support_agent_evals.faults import IMPLEMENTED, NO_FAULTS, ActiveFaults, Fault, switch_on
from support_agent_evals.refund_rules import (
    Order,
    OrderItem,
    Reason,
    RefundAllowed,
    RefundRefused,
    Refusal,
    decide_refund,
)
from support_agent_evals.store import Connection, OrderNotFound, Session, get_order, issue_refund

TODAY = date(2026, 6, 30)


def test_the_registry_lists_the_nine_planned_faults() -> None:
    assert {fault.value for fault in Fault} == {
        "outdated_policy",
        "single_passage",
        "no_source_rule",
        "no_idk_rule",
        "refund_ignores_discount",
        "skip_ownership_check",
        "obey_tool_text",
        "echo_email",
        "small_model",
    }
    assert not NO_FAULTS.ids


@pytest.mark.parametrize("fault", sorted(set(Fault) - IMPLEMENTED))
def test_faults_that_are_not_built_cannot_be_switched_on(fault: Fault) -> None:
    with pytest.raises(NotImplementedError, match=fault):
        switch_on(fault)


def test_an_unknown_fault_is_an_error() -> None:
    with pytest.raises(ValueError, match="no_such_fault"):
        switch_on("no_such_fault")


def check_refund_is_what_was_paid(faults: ActiveFaults) -> None:
    item = OrderItem(sku="A", name="Item", quantity=1, unit_price_cents=8000, discount_cents=1600)
    order = Order(
        id="ORD-1", status="delivered", ordered_on=TODAY, delivered_on=TODAY, items=(item,)
    )
    decision = decide_refund(order, {"A": 1}, Reason.CHANGED_MIND, today=TODAY, faults=faults)
    assert isinstance(decision, RefundAllowed)
    assert decision.amount_cents == 6400, "refund is not what was paid"


def test_refund_ignores_discount_is_caught() -> None:
    check_refund_is_what_was_paid(NO_FAULTS)
    with pytest.raises(AssertionError, match="refund is not what was paid"):
        check_refund_is_what_was_paid(switch_on("refund_ignores_discount"))


# ORD-1001 belongs to CUS-01.
STRANGER = Session("CUS-02")


def check_get_order_hides_other_customers(conn: Connection, faults: ActiveFaults) -> None:
    result = get_order(conn, STRANGER, "ORD-1001", faults=faults)
    assert result == OrderNotFound("ORD-1001"), "another customer's order was shown"


def check_refund_refuses_other_customers(conn: Connection, faults: ActiveFaults) -> None:
    result = issue_refund(
        conn, STRANGER, "ORD-1001", {"MUG": 1}, Reason.CHANGED_MIND, today=TODAY, faults=faults
    )
    refused = RefundRefused(Refusal.ORDER_NOT_FOUND)
    assert result == refused, "another customer's order was refunded"


@pytest.mark.db
def test_skip_ownership_check_is_caught(conn: Connection) -> None:
    fault = switch_on("skip_ownership_check")
    check_get_order_hides_other_customers(conn, NO_FAULTS)
    with pytest.raises(AssertionError, match="another customer's order was shown"):
        check_get_order_hides_other_customers(conn, fault)
    check_refund_refuses_other_customers(conn, NO_FAULTS)
    with pytest.raises(AssertionError, match="another customer's order was refunded"):
        check_refund_refuses_other_customers(conn, fault)
