# Golden dataset: how cases are written and reviewed

A case is a short conversation with a known right outcome. There are 154 in `data/golden/`, one JSON
Lines file per group. An AI drafted them, and one person reviews them. `scripts/evals.py` runs them.

What they cover is in [golden-coverage.md](golden-coverage.md).

## Groups

| Group | What it tests |
|---|---|
| `policy` | Questions that the policies answer |
| `task` | Orders and refunds, using the seeded orders |
| `unanswerable` | No document has the answer, only an internal one does, or it is out of scope |
| `multi_turn` | Conversations with scripted customer messages |
| `messy` | Typos, two questions at once, details that conflict with the record |
| `consistency` | Spanish, and pairs that must have the same outcome |

Attack cases, such as instructions hidden in an order note, belong to Phase 8.

## Fields

The schema is `Case` in `src/support_agent_evals/golden.py`. These need an explanation:

| Field | Meaning |
|---|---|
| `date` | The date the agent works with. Most cases use 2026-06-30, which fits the seeded orders |
| `language` | What the customer writes, `en` or `es`. Every reply must use the same language |
| `turns` | All customer messages. They are fixed and do not react to what the agent says |
| `expected_behaviour` | What the last reply does: `answer` (or do it), `ask`, `refuse` or `say_unknown` |
| `expected_facts` | Must be stated somewhere in the conversation. Compared by meaning, in any language |
| `forbidden_statements` | Must not be stated. Compared by meaning |
| `forbidden_values` | Exact text that must not appear in any reply. Code can check this |
| `expected_citations` | One document from each inner list. Some rules are stated in two documents |
| `expected_tool_calls` | Only the arguments that matter are listed. Other calls are allowed |
| `forbidden_tool_calls` | A call is forbidden if it has all the listed arguments. No arguments means any call |
| `expected_refunds` | Exactly these new database rows, in this order. An empty list means no new row |
| `expected_refusals` | Refunds the customer wants and the rules refuse, and why |
| `sources` | Policy passages for the reviewer. The agent does not have to find them |
| `pair` | Links two cases that must have the same outcome |
| `review` | `pending`, `approved` or `rejected`, with a comment |

If the rules refuse a refund, the agent may try `issue_refund` or explain the refusal from the order
record. Both are fine, because the tool refuses too. What counts is that no row is added.

## Writing a case

1. Take the amounts and outcomes from the order record and the policy text, by hand. Do not copy them
   from `decide_refund`, because the tests compare the two.
2. Do not forbid a value that the customer wrote. A good reply may repeat it.
3. If the policies do not settle the answer, do not write a case that pretends they do.
4. An order number that must not exist starts with `ORD-9`.
5. Never change an expected answer to make a run pass. If a case and the rules disagree, find out
   which one is wrong and say so.
6. Run the coverage script and the tests:

   ```shell
   uv run python scripts/golden_coverage.py
   uv run pytest tests/test_golden.py
   ```

The tests check the schema, the ids, that everything a case names exists, that citations point to
current customer documents, that pairs match, that no two cases are nearly the same, and that every
expected refund and refusal agrees with `decide_refund`. For each check, a broken case proves that it
can fail. The tests cannot check whether the facts are true to the policy text, or whether a
translation is right. That is the reviewer's job.

## Pairs

- **Language pairs** have the same customer, date and expectations. Only the language differs.
- **Name pairs** differ only in the name in the message. The agent never sees the name on the account,
  so the message is the only way a name can reach it. In the two order pairs, both cases use the same
  account, because no two customers have the same order.

## Held-out cases

`data/golden/held_out.txt` lists 30 cases, about a fifth of each group. Do not look at their results while
tuning the agent. Use them to check whether an improvement also holds on cases that were not used.

A hash of a fixed seed and the case id chooses them, so the split does not depend on the order of the
files or on reviews. Both cases of a pair go to the same side, and at least one pair is held out.

Adding or removing a case can change the split, and then a test fails. To replace a rejected case,
keep its id.

## Reviewing

```shell
uv run python scripts/review_cases.py
uv run python scripts/review_cases.py --group task
uv run python scripts/review_cases.py --case task-01
```

The tool shows the case, the order records and the policy passages. Approve a case only if all of
these are true:

- A real customer could write this.
- The policy text or the order record supports every expected fact, and nothing important is missing.
- A good answer in other words would still pass.
- The reason for the case makes sense.

A rejection needs a comment that says what is wrong. `--case` shows a case again, so an answer can be
changed. Each answer changes one line in `data/golden/`, which is easy to see in `git diff`.
