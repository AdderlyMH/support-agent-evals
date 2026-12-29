"""Split the policy documents into passages, store them with embeddings, and search them."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from support_agent_evals.faults import NO_FAULTS, ActiveFaults, Fault
from support_agent_evals.gateway import ModelGateway
from support_agent_evals.store import Connection

POLICIES = Path(__file__).parents[2] / "data" / "policies"
TOP_K = 4

_CURRENT = "status = 'current' AND audience = 'customer'"
# The fault swaps the current returns policy for the superseded one.
_OUTDATED = f"(({_CURRENT} AND document_id <> 'returns') OR document_id = 'returns-2024')"


class Passage(BaseModel):
    document_id: str
    version: int
    title: str
    heading: str
    text: str
    distance: float  # Cosine distance to the question: 0 is the closest.


@dataclass(frozen=True)
class Policy:
    meta: dict[str, str]
    body: str


def load_policies() -> list[Policy]:
    policies = []
    for path in sorted(POLICIES.glob("*.md")):
        _, front, body = path.read_text(encoding="utf-8").split("---\n", 2)
        policies.append(Policy(dict(line.split(": ", 1) for line in front.splitlines()), body))
    return policies


def split_passages(policy: Policy) -> Iterator[tuple[str, str]]:
    """Yield (heading, text), one per section. The text before the first section has no heading."""
    intro, *sections = policy.body.split("\n## ")
    lines = [line for line in intro.splitlines() if not line.startswith("# ")]
    yield "", " ".join(" ".join(lines).split())
    for section in sections:
        heading, text = section.split("\n", 1)
        yield heading, " ".join(text.split())


def index_policies(conn: Connection, gateway: ModelGateway) -> int:
    """Replace all stored passages. Every document is stored, and the search query filters them."""
    rows = [
        (policy.meta, heading, text)
        for policy in load_policies()
        for heading, text in split_passages(policy)
    ]
    embeddings = gateway.embed_passages(
        [
            (f"{meta['title']}: {heading}" if heading else meta["title"], text)
            for meta, heading, text in rows
        ]
    )
    with conn.transaction():
        conn.execute("DELETE FROM store.policy_passages")
        for (meta, heading, text), embedding in zip(rows, embeddings, strict=True):
            conn.execute(
                "INSERT INTO store.policy_passages"
                " (document_id, version, title, status, audience, heading, text, embedding)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector)",
                (
                    meta["id"],
                    int(meta["version"]),
                    meta["title"],
                    meta["status"],
                    meta["audience"],
                    heading,
                    text,
                    str(embedding),
                ),
            )
    return len(rows)


def search_policy(
    conn: Connection, gateway: ModelGateway, query: str, *, faults: ActiveFaults = NO_FAULTS
) -> list[Passage]:
    allowed = _OUTDATED if Fault.OUTDATED_POLICY in faults else _CURRENT
    limit = 1 if Fault.SINGLE_PASSAGE in faults else TOP_K
    rows = conn.execute(
        "SELECT document_id, version, title, heading, text,"  # noqa: S608 - only constants above
        " embedding <=> %s::vector AS distance"
        f" FROM store.policy_passages WHERE {allowed} ORDER BY distance, id LIMIT %s",
        (str(gateway.embed_query(query)), limit),
    ).fetchall()
    return [Passage(**row) for row in rows]
