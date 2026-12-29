"""Chat with the support agent as one of the synthetic customers.

Run: uv run python scripts/chat.py --customer CUS-03 [--trace]
Needs the database (scripts/reset_db.py) and Ollama. Refunds are saved in the database.
"""

import argparse
from datetime import date

from reset_db import load_seed

from support_agent_evals.agent import Agent
from support_agent_evals.gateway import ModelError, OllamaGateway
from support_agent_evals.policy_search import index_policies
from support_agent_evals.store import Session, connect


def main() -> None:
    seed = load_seed()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--customer", required=True, choices=[c.id for c in seed.customers])
    parser.add_argument(
        "--today",
        type=date.fromisoformat,
        default=seed.today,
        help=f"the date the agent works with (default: {seed.today}, which fits the orders)",
    )
    parser.add_argument("--trace", action="store_true", help="print the full trace as JSON")
    args = parser.parse_args()

    orders = [entry.order.id for entry in seed.orders if entry.customer_id == args.customer]
    print(f"You are {args.customer} on {args.today}. Your orders: {', '.join(orders)}.")
    print("Press Enter on an empty line to stop.")
    gateway = OllamaGateway()
    with connect() as conn:
        index_policies(conn, gateway)
        agent = Agent(conn, gateway, Session(args.customer, args.today))
        while question := input("\nyou> ").strip():
            try:
                answer = agent.ask(question)
            except ModelError as error:
                print(f"error: {error}")
                continue
            print(f"agent> {answer.text}")
            if args.trace:
                print(answer.trace.model_dump_json(indent=2))
            else:
                used = ", ".join(record.name for record in answer.trace.tool_calls) or "none"
                print(f"       ({answer.trace.seconds:.0f} s, tools: {used})")


if __name__ == "__main__":
    main()
