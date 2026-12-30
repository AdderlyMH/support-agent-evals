"""Score the policy search on its own: which documents came back for a case, and in what place.

Pure functions. No database and no model. The metrics are explained in
docs/adr/0005-retrieval-evaluation.md.
"""

from collections.abc import Sequence, Set

from pydantic import BaseModel, ConfigDict, Field

from support_agent_evals.policy_search import Passage

# One inner tuple is one need, and any one of its documents meets it.
Needs = Sequence[Sequence[str]]


class Found(BaseModel):
    """One returned passage."""

    model_config = ConfigDict(frozen=True)

    document_id: str
    heading: str = ""
    text: str = Field(default="", exclude=True)  # Not saved: it is in the policy files.

    @property
    def id(self) -> str:
        """Written like `sources` in the golden cases."""
        return f"{self.document_id}#{self.heading}" if self.heading else self.document_id


class Search(BaseModel):
    query: str
    found: list[Found]  # The closest first.


class Score(BaseModel):
    """The searches of one case, taken together."""

    needs: int
    met: int  # Needs with at least one of their documents returned.
    returned: int  # Different passages.
    right: int  # Of those, passages of a document that some need accepts.
    rank: int | None  # The best place of a right document in any one search.
    hidden: list[str] = []  # Passages that customers must not see: superseded or internal.

    @property
    def recall(self) -> float:
        return self.met / self.needs

    @property
    def all_found(self) -> bool:
        return self.met == self.needs

    @property
    def precision(self) -> float | None:
        """None if nothing was returned."""
        return self.right / self.returned if self.returned else None

    @property
    def reciprocal_rank(self) -> float:
        return 1 / self.rank if self.rank else 0.0


def to_search(query: str, passages: Sequence[Passage]) -> Search:
    return Search(
        query=query,
        found=[Found(document_id=p.document_id, heading=p.heading, text=p.text) for p in passages],
    )


def met(need: Sequence[str], searches: Sequence[Search]) -> bool:
    return any(found.document_id in need for search in searches for found in search.found)


def score(searches: Sequence[Search], needs: Needs, public: Set[str]) -> Score:
    """`public` holds the ids of the documents that customers may see."""
    if not needs or not all(needs):
        raise ValueError("a case without expected documents has no score")
    accepted = {document_id for need in needs for document_id in need}
    passages = list(dict.fromkeys(found for search in searches for found in search.found))
    ranks = [
        place
        for search in searches
        for place, found in enumerate(search.found, start=1)
        if found.document_id in accepted
    ]
    return Score(
        needs=len(needs),
        met=sum(met(need, searches) for need in needs),
        returned=len(passages),
        right=sum(found.document_id in accepted for found in passages),
        rank=min(ranks, default=None),
        hidden=[found.id for found in passages if found.document_id not in public],
    )
