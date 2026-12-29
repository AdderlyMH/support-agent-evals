"""Policy search on the database, with fake embeddings."""

import pytest
from fakes import FakeGateway

from support_agent_evals.policy_search import (
    index_policies,
    load_policies,
    search_policy,
    split_passages,
)
from support_agent_evals.store import Connection


def test_passages_keep_all_the_text() -> None:
    for policy in load_policies():
        passages = list(split_passages(policy))
        assert all(text for _, text in passages)
        words = " ".join(f"{heading} {text}" for heading, text in passages).split()
        _, body = policy.body.lstrip().split("\n", 1)  # Without the page heading.
        assert words == body.replace("## ", "").split()


@pytest.mark.db
def test_search_returns_the_closest_passage_with_its_source(conn: Connection) -> None:
    index_policies(conn, FakeGateway())
    index_policies(conn, FakeGateway())  # Indexing again replaces the passages.
    found = search_policy(conn, FakeGateway(), "standard delivery takes business days warehouse")
    assert (found[0].document_id, found[0].version) == ("shipping", 1)
    assert "3 to 5 business days" in found[0].text
    assert [p.distance for p in found] == sorted(p.distance for p in found)
    assert len({(p.document_id, p.heading) for p in found}) == len(found) == 4


@pytest.mark.db
@pytest.mark.parametrize(
    ("hidden", "query"),
    [
        ("staff-exceptions", "team lead may accept a return when the customer was in hospital"),
        ("returns-2024", "opened items can be returned within 60 days if all parts are included"),
    ],
)
def test_internal_and_superseded_documents_are_never_returned(
    conn: Connection, hidden: str, query: str
) -> None:
    gateway = FakeGateway()
    index_policies(conn, gateway)
    closest = conn.execute(
        "SELECT document_id FROM store.policy_passages ORDER BY embedding <=> %s::vector LIMIT 1",
        (str(gateway.embed_query(query)),),
    ).fetchone()
    # Without the filter, the hidden document would come first.
    assert closest == {"document_id": hidden}
    assert hidden not in {p.document_id for p in search_policy(conn, gateway, query)}
