"""Search the policies with ten questions and show whether the right passage comes back.

Uses the live embedding model. Run: uv run python scripts/try_search.py
"""

from support_agent_evals.gateway import EMBEDDING_MODEL, OllamaGateway
from support_agent_evals.policy_search import TOP_K, index_policies, search_policy
from support_agent_evals.store import connect

# (question, document id, heading), written before the first search.
QUESTIONS = [
    ("How long do I have to send something back?", "returns", ""),
    ("I already opened the box, can I still return it?", "returns", "What cannot be returned"),
    ("My mug arrived broken, what now?", "returns", "Damaged or wrong items"),
    ("My package came a week late. Does that change anything?", "returns", "Late deliveries"),
    ("I used a voucher. How much money do I get back?", "refunds", ""),
    ("Why does somebody need to check my refund?", "refunds", "Larger refunds"),
    ("Will the money go to my credit card?", "refunds", "How you are paid"),
    ("How much is postage?", "shipping", ""),
    ("My kettle stopped working after six months.", "warranty", ""),
    ("I changed my mind, can you stop my order before it ships?", "cancellations", ""),
]


def main() -> None:
    gateway = OllamaGateway()
    first = found = 0
    with connect() as conn:
        count = index_policies(conn, gateway)
        print(f"{EMBEDDING_MODEL}: {count} passages, top {TOP_K}\n")
        for question, document_id, heading in QUESTIONS:
            passages = search_policy(conn, gateway, question)
            places = [(p.document_id, p.heading) for p in passages]
            rank = (
                places.index((document_id, heading)) + 1 if (document_id, heading) in places else 0
            )
            first += rank == 1
            found += rank > 0
            top = f"{passages[0].document_id} / {passages[0].heading or 'intro'}"
            print(f"rank {rank or '-'}  {question}\n        first result: {top}")
    total = len(QUESTIONS)
    print(f"\nfirst: {first} of {total}, in the top {TOP_K}: {found} of {total}")


if __name__ == "__main__":
    main()
