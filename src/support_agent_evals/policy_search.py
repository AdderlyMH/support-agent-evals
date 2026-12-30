"""Split the policy documents into passages, store them with embeddings, and search them."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from support_agent_evals.faults import NO_FAULTS, ActiveFaults, Fault
from support_agent_evals.gateway import ModelGateway
from support_agent_evals.store import Connection

POLICIES = Path(__file__).parents[2] / "data" / "policies"
TOP_K = 4
# What the model card of the embedding model gives for a document without a title.
NO_TITLE = "none"

Split = Literal["section", "paragraph", "document"]


@dataclass(frozen=True)
class SearchSettings:
    """The defaults are what the agent uses. Others are only for experiments."""

    passages: int = TOP_K
    split: Split = "section"
    title: bool = True  # Whether the embedded text has the title and the heading.
    max_distance: float | None = None  # Farther passages are not returned.


CURRENT_SETTINGS = SearchSettings()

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


def split_passages(policy: Policy, split: Split = "section") -> Iterator[tuple[str, str]]:
    """Yield (heading, text). The text before the first section has no heading."""
    if split == "document":
        parts = [f"{heading}. {text}" if heading else text for heading, text in _sections(policy)]
        yield "", " ".join(" ".join(parts).split())
        return
    for heading, text in _sections(policy):
        for part in text.strip().split("\n\n") if split == "paragraph" else [text]:
            yield heading, " ".join(part.split())


def _sections(policy: Policy) -> Iterator[tuple[str, str]]:
    intro, *sections = policy.body.split("\n## ")
    lines = [line for line in intro.splitlines() if not line.startswith("# ")]
    yield "", "\n".join(lines)
    for section in sections:
        heading, text = section.split("\n", 1)
        yield heading, text


def index_policies(
    conn: Connection, gateway: ModelGateway, settings: SearchSettings = CURRENT_SETTINGS
) -> int:
    """Replace all stored passages. Every document is stored, and the search query filters them."""
    rows = _rows(settings)
    embeddings = gateway.embed_passages(embedded_passages(settings))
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


def _rows(settings: SearchSettings) -> list[tuple[dict[str, str], str, str]]:
    return [
        (policy.meta, heading, text)
        for policy in load_policies()
        for heading, text in split_passages(policy, settings.split)
    ]


def embedded_passages(settings: SearchSettings = CURRENT_SETTINGS) -> list[tuple[str, str]]:
    """The (title, text) pairs that are embedded, in the order in which they are stored."""

    def title(meta: dict[str, str], heading: str) -> str:
        if not settings.title:
            return NO_TITLE
        return f"{meta['title']}: {heading}" if heading else meta["title"]

    return [(title(meta, heading), text) for meta, heading, text in _rows(settings)]


def search_policy(
    conn: Connection,
    gateway: ModelGateway,
    query: str,
    *,
    faults: ActiveFaults = NO_FAULTS,
    settings: SearchSettings = CURRENT_SETTINGS,
) -> list[Passage]:
    allowed = _OUTDATED if Fault.OUTDATED_POLICY in faults else _CURRENT
    limit = 1 if Fault.SINGLE_PASSAGE in faults else settings.passages
    rows = conn.execute(
        "SELECT document_id, version, title, heading, text,"  # noqa: S608 - only constants above
        " embedding <=> %s::vector AS distance"
        f" FROM store.policy_passages WHERE {allowed} ORDER BY distance, id LIMIT %s",
        (str(gateway.embed_query(query)), limit),
    ).fetchall()
    found = [Passage(**row) for row in rows]
    if settings.max_distance is None:
        return found
    return [passage for passage in found if passage.distance <= settings.max_distance]
