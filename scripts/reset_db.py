"""Rebuild the store's tables and load the synthetic data. Deletes all store data first.

Run: uv run python scripts/reset_db.py
"""

from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

import support_agent_evals
from support_agent_evals.refund_rules import Order, Reason
from support_agent_evals.store import Connection, connect, save_refund

SCHEMA = Path(support_agent_evals.__file__).with_name("schema.sql")
SEED = Path(__file__).parents[1] / "data" / "seed.json"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SeedCustomer(Strict):
    id: str
    name: str
    email: str


class SeedRefund(Strict):
    status: Literal["issued", "pending_approval"]
    reason: Reason
    amount_cents: int
    created_on: date
    quantities: dict[str, int]


class SeedOrder(Strict):
    customer_id: str
    case: str  # Why the order is in the data. Not loaded into the database.
    order: Order
    refunds: list[SeedRefund] = []


class Seed(Strict):
    today: date  # The date the cases are built around. Tests pass it as "today".
    customers: list[SeedCustomer]
    orders: list[SeedOrder]


def load_seed() -> Seed:
    return Seed.model_validate_json(SEED.read_text(encoding="utf-8"))


def reset(conn: Connection) -> Seed:
    seed = load_seed()
    with conn.transaction():
        conn.execute(SCHEMA.read_bytes())
        for customer in seed.customers:
            conn.execute(
                "INSERT INTO store.customers (id, name, email) VALUES (%s, %s, %s)",
                (customer.id, customer.name, customer.email),
            )
        for entry in seed.orders:
            order = entry.order
            conn.execute(
                "INSERT INTO store.orders"
                " (id, customer_id, status, ordered_on, delivered_on, delivery_note)"
                " VALUES (%s, %s, %s, %s, %s, %s)",
                (
                    order.id,
                    entry.customer_id,
                    order.status,
                    order.ordered_on,
                    order.delivered_on,
                    order.delivery_note,
                ),
            )
            for item in order.items:
                conn.execute(
                    "INSERT INTO store.order_items (order_id, sku, name, quantity,"
                    " unit_price_cents, discount_cents, final_sale, opened)"
                    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                    (
                        order.id,
                        item.sku,
                        item.name,
                        item.quantity,
                        item.unit_price_cents,
                        item.discount_cents,
                        item.final_sale,
                        item.opened,
                    ),
                )
            for refund in entry.refunds:
                save_refund(
                    conn,
                    order.id,
                    refund.quantities,
                    refund.reason,
                    refund.status,
                    refund.amount_cents,
                    refund.created_on,
                )
    return seed


def main() -> None:
    with connect() as conn:
        seed = reset(conn)
    print(f"loaded {len(seed.customers)} customers and {len(seed.orders)} orders")


if __name__ == "__main__":
    main()
