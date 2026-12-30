# ADR 0002: store and tools

- Status: Accepted
- Date: 2026-12-29

## Context

The agent will read orders and pay refunds through two tools, `get_order` and `issue_refund`. A
language model chooses the arguments. It can be wrong, and a customer or a hidden instruction can
mislead it. The tools must stay safe even when the model asks for the wrong thing.

## Decisions

### Code computes the amount

`issue_refund` takes the order, the items with quantities, and a reason. It has no amount argument.
A pure function works out the amount from the order record, or refuses.

- The model cannot pay a wrong amount through bad arithmetic or because a customer insisted.
- The rules can be tested completely without a model or a database.
- The model still chooses the reason, and it cannot verify it. So `damaged` and `wrong_item` never pay
  by themselves: a person must approve, whatever the item or the amount. At first this covered only
  opened and final sale items. But the opened flag can be missing, and a customer usually has to open
  an item to see the damage.

### Identity comes from the session

The caller passes a `Session` with the signed-in customer. No tool argument names a customer, so the
model has no way to ask for someone else. The query filters by customer, and another customer's order
gives the same answer as one that does not exist. A different answer would reveal which order numbers
are real.

### Double refunds are prevented by a row lock

`issue_refund` runs in one transaction and starts by locking the order row (`SELECT ... FOR UPDATE`).
A second call for the same order waits, then reads what the first one saved and refuses.

- Refunds waiting for approval reserve their quantities, so a repeated request is refused too.
- The lock covers the whole order, because the approval limit is also per order.
- This relies on PostgreSQL's default isolation level, READ COMMITTED. At REPEATABLE READ, the second
  call could read old data after waiting. `connect()` uses the default.

## Other choices

- **Plain SQL and psycopg**, no ORM: there are five tables and a few queries.
- **No database password:** the port is open to the local computer only, and all data is synthetic.
- **Planted faults** are passed in as an argument, never read from the environment, so one cannot be
  left on by accident.

## Consequences

- Nothing can approve or reject a pending refund yet. Rejecting one must also free its quantities.
- The approval limit is per order. Several orders just under the limit are each paid without a check.
- "Paying" means saving a refund with the status `issued`. There is no payment provider.
