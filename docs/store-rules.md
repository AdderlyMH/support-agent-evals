# Store rules: when a refund is paid

The rules are code in `src/support_agent_evals/refund_rules.py`. Customers read them in
`data/policies/`. A test checks that both state the same numbers.

| Topic | Rule | Answer when it is not met |
|---|---|---|
| Delivery | The order must be delivered | `not_delivered` |
| Return window | Day 30 after delivery is the last day, day 31 is too late. This applies to every reason | `window_closed` |
| Final sale | Not refunded, unless the reason is `damaged` or `wrong_item` | `final_sale` |
| Opened items | Not refunded, unless the reason is `damaged` or `wrong_item` | `opened` |
| Damaged or wrong item | If the item is opened or final sale, a person must approve, whatever the amount | Recorded as `pending_approval` |
| Amount | What was actually paid for the item, after the discount. Delivery fees are not refunded | `nothing_paid` if that is zero |
| Quantity | A whole number, from 1 up to the number bought | `invalid_quantity` |
| Already refunded | Units that were refunded, or are waiting for approval, cannot be refunded again | `already_refunded` |
| Approval limit | A person must approve when the total for the order is above $100.00. Exactly $100.00 is paid at once. The total includes earlier refunds and those waiting for approval | Recorded as `pending_approval` |
| Several items | One refused item refuses the whole request, and nothing is paid | The reason and the item |

Other answers: `order_not_found`, `no_items` and `unknown_item`.

## Details

- **Money** is integer cents.
- **Rounding:** if a discount does not divide evenly, single-unit refunds can differ by one cent.
  Together they add up to exactly what was paid.
- **"Today"** is passed in by the caller. The rules never read the clock.
- **`late`** has no special treatment. It is recorded, and the normal rules apply.
- **Opened** is a fact stored with the order. The customer or the agent cannot set it.
- **Staff exceptions** (`data/policies/staff-exceptions.md`) are made by people. The code has none.
