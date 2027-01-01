"""Ragas as a second scorer for the policy search. Only this and faithfulness.py import Ragas.

It uses the two metrics that compare ids. They need no model. It is not a script.
"""

import asyncio
import os
import warnings
from collections.abc import Sequence

# Ragas sends usage data unless this is set. It reads the variable once, so this comes first.
os.environ["RAGAS_DO_NOT_TRACK"] = "true"

with warnings.catch_warnings():
    # These imports go away in Ragas 1.0. The version is pinned in pyproject.toml.
    warnings.simplefilter("ignore", DeprecationWarning)
    from ragas import SingleTurnSample
    from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall

import langsmith
from retrieval_report import RagasScore

from support_agent_evals.policy_search import load_policies, split_passages
from support_agent_evals.retrieval_scoring import Found, Needs, Search


def ragas_score(searches: Sequence[Search], needs: Needs) -> RagasScore:
    accepted = sorted({document_id for need in needs for document_id in need})
    found = [passage for search in searches for passage in search.found]
    documents = [passage.document_id for passage in found]
    passages = [passage.id for passage in found]
    references = [
        Found(document_id=policy.meta["id"], heading=heading).id
        for policy in load_policies()
        if policy.meta["id"] in accepted
        for heading, _ in split_passages(policy)
    ]

    def run(metric: IDBasedContextPrecision | IDBasedContextRecall, ids: list[str]) -> float:
        wanted = references if ids is passages else accepted
        sample = SingleTurnSample(retrieved_context_ids=ids, reference_context_ids=wanted)
        # Ragas uses LangChain, which can send traces to LangSmith. The agent switches it off too.
        with langsmith.tracing_context(enabled=False):
            return float(asyncio.run(metric.single_turn_ascore(sample)))

    # Without any passage, Ragas gives NaN for the precision.
    return RagasScore(
        recall=run(IDBasedContextRecall(), documents),
        precision=run(IDBasedContextPrecision(), passages) if found else None,
        document_precision=run(IDBasedContextPrecision(), documents) if found else None,
    )
