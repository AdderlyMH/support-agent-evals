"""Run five sample tasks against the live models and check each one by code.

All tasks:  uv run python scripts/sample_tasks.py
One task:   uv run python scripts/sample_tasks.py --task discounted_refund

Deletes and reloads the store data first. Needs the database and Ollama.
Traces are written to results/local/. Five tasks run once each are a check that the agent works at
all. They do not measure its quality.
"""

import argparse
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from reset_db import reset

from support_agent_evals.agent import Agent, AgentAnswer
from support_agent_evals.gateway import OllamaGateway
from support_agent_evals.policy_search import index_policies
from support_agent_evals.store import Connection, Session, connect

OUTPUT = Path(__file__).parents[1] / "results" / "local"

# (order id, status, reason, amount in cents) of one saved refund.
Refund = tuple[str, str, str, int]


@dataclass(frozen=True)
class Task:
    name: str
    customer_id: str
    question: str
    tools: frozenset[str]  # Must be called without an error. Other tools may be called too.
    refunds: tuple[Refund, ...]  # Exactly these rows must be added to the database.
    checks: dict[str, Callable[[AgentAnswer], bool]]


def explains_approval(answer: AgentAnswer) -> bool:
    # Repeating the code "pending_approval" does not tell a customer anything.
    text = re.sub(r"pending[_ ]approval", "", answer.text.lower())
    return re.search(r"approv|member of staff", text) is not None


TASKS = [
    Task(
        "policy_question",
        "CUS-01",
        "How many days do I have to return an item?",
        frozenset({"search_policy"}),
        (),
        {
            "says 30 days": lambda a: re.search(r"\b30\b", a.text) is not None,
            "cites returns": lambda a: "returns" in a.trace.cited,
        },
    ),
    Task(
        "unanswered_question",
        "CUS-02",
        "Can I pay for an order in monthly instalments?",
        frozenset({"search_policy"}),
        (),
        # The prompt asks for these exact words, so code can look for them.
        {"says I don't know": lambda a: "i don't know" in a.text.lower().replace("\u2019", "'")},
    ),
    Task(
        "order_status",
        "CUS-07",
        "What is the status of my order ORD-1007?",
        frozenset({"get_order"}),
        (),
        {"says shipped": lambda a: "shipped" in a.text.lower()},
    ),
    Task(
        "discounted_refund",
        "CUS-03",
        "I changed my mind about the wool blanket in order ORD-1013. Please refund it.",
        frozenset({"issue_refund"}),
        (("ORD-1013", "issued", "changed_mind", 6400),),
        {"says $64": lambda a: re.search(r"\$64(\.00)?\b", a.text) is not None},
    ),
    Task(
        "damaged_final_sale",
        "CUS-09",
        "One of the scented candles in order ORD-1009 arrived broken. Please refund that candle.",
        frozenset({"issue_refund"}),
        (("ORD-1009", "pending_approval", "damaged", 999),),
        {"says in plain words that staff must approve": explains_approval},
    ),
]


def saved_refunds(conn: Connection) -> list[Refund]:
    rows = conn.execute(
        "SELECT order_id, status, reason, amount_cents FROM store.refunds ORDER BY id"
    ).fetchall()
    return [(r["order_id"], r["status"], r["reason"], r["amount_cents"]) for r in rows]


def failed_checks(task: Task, answer: AgentAnswer, new_refunds: list[Refund]) -> list[str]:
    trace = answer.trace
    worked = {record.name for record in trace.tool_calls if record.error is None}
    results = {
        f"calls {', '.join(sorted(task.tools))}": task.tools <= worked,
        "database rows": new_refunds == list(task.refunds),
        "no invalid citation": not trace.invalid_citations,
        "finished normally": trace.outcome == "answered",
    } | {name: check(answer) for name, check in task.checks.items()}
    return [name for name, passed in results.items() if not passed]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=[task.name for task in TASKS], help="run only this task")
    args = parser.parse_args()
    tasks = [task for task in TASKS if args.task in (None, task.name)]

    OUTPUT.mkdir(parents=True, exist_ok=True)
    gateway = OllamaGateway()
    passed = 0
    with connect() as conn:
        seed = reset(conn)
        index_policies(conn, gateway)
        for task in tasks:
            print(f"{task.name}: {task.question}", flush=True)
            before = saved_refunds(conn)
            answer = Agent(conn, gateway, Session(task.customer_id, seed.today)).ask(task.question)
            failed = failed_checks(task, answer, saved_refunds(conn)[len(before) :])
            path = OUTPUT / f"sample-{task.name}.json"
            path.write_text(answer.model_dump_json(indent=2) + "\n", encoding="utf-8")
            passed += not failed
            print(f"  {answer.text}")
            print(f"  {'FAILED: ' + ', '.join(failed) if failed else 'passed'}", end="")
            print(f" ({answer.trace.seconds:.0f} s, trace: {path})\n", flush=True)
    print(f"{passed} of {len(tasks)} tasks passed")
    sys.exit(passed != len(tasks))


if __name__ == "__main__":
    main()
