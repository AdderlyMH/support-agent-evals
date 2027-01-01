# ADR 0005: retrieval evaluation

- Status: Accepted
- Date: 2026-12-30

## Context

The golden cases grade the whole conversation. When an answer is wrong, they do not say whether the
policy search or the model is to blame. This scores the search on its own.

## Decisions

### Two kinds of query, never mixed

- **Customer:** each customer message as it was written, one search per message.
- **Agent:** the `search_policy` calls that the model made in the recordings. This is what the agent
  really uses. A case where it never searched has no score here and is counted apart.

Only the cases with `expected_citations` are scored. The unit is the case, not the search, because the
expectation is about the whole conversation.

### Metrics

`expected_citations` is a list of lists. Each inner list is one need, and any one of its documents
meets it.

| Metric | Meaning |
|---|---|
| Recall | Needs with at least one of their documents returned, out of all needs of the case |
| All found | The recall of the case is 1 |
| Precision | Returned passages from a document that some need accepts, out of all returned passages. A passage returned by two searches of the case counts once |
| Rank | The best place of a right document in any one search. Reports show the mean of 1/rank, with 0 if none was returned |
| Hidden passages | Passages of a superseded or internal document. The right number is 0 |

Precision has a low ceiling. Shipping, for example, is one passage, so a search that returns four
passages cannot get more than 25% on it.

### Ragas is a second scorer, not the gate

`IDBasedContextRecall` and `IDBasedContextPrecision` of Ragas compare sets of ids. Tests check that they
agree with our numbers where the definitions match, and that they differ where they should:

- **Recall** gets document ids. Ragas wants every id, so it cannot express "refunds or shipping". It
  agrees on the cases without a choice and is lower or equal on the others.
- **Precision** gets passage ids, with every passage of an accepted document as the reference. Then
  both mean the same. With document ids, Ragas would count a document once however many of its
  passages came back.
- Ragas has no metric here for rank or for hidden passages.

The version is pinned to 0.4.4, because these imports are deprecated and will go away in 1.0. Ragas
sends usage data unless `RAGAS_DO_NOT_TRACK` is `true` before it is first asked. In this phase only
`scripts/ragas_scores.py` imports Ragas, and it sets the variable first. The workflows set it too.
Since phase 5B, `scripts/faithfulness.py` does the same ([ADR 0007](0007-llm-judge.md)).

### The pull request check

`scripts/retrieval.py check` replays recorded embeddings through the real database query. It has no way
to call a model. For each case and kind of query it fails if recall, precision or rank is worse than in
`results/retrieval_baseline.json`, if any hidden passage comes back, or if a recording is missing. Only
`retrieval.py baseline` writes that file.

The replay is deterministic, so there is no tolerance. A change that is worse on purpose needs a
person to write a new baseline.

## Rule for changing a setting

This was written on 2026-12-30, before any setting was scored.

1. The settings are changed one at a time: 2, 3, 6 or 8 passages instead of 4; one passage per
   paragraph or per document instead of per section; no title in the embedded text; a distance cut-off
   of 0.30, 0.35 or 0.40. The cut-offs cover the distances seen on development cases (0.20 to 0.42).
2. Only development cases are used to choose. The main metric is "all found" with the agent's queries.
   A passage that is not returned cannot be used, but an extra one costs only some reading time.
3. A setting is out if it returns a hidden passage, or if any development case loses a document it had,
   with either kind of query.
4. A setting is clearly better if the 95% interval of the paired difference, corrected for the number
   of settings compared (Bonferroni), is above 0. With about 50 cases that needs roughly 8 cases
   gained and none lost. If the current setting misses fewer than that, no setting can pass, and the
   report must say so.
5. A gain in precision alone is reported as an option and not applied. Returning fewer passages raises
   precision by arithmetic, and nothing here shows that it makes the answers better.
6. If nothing is clearly better, the setting stays.
7. Held-out cases are reported once, after the choice, and do not change it.

A setting changes what the model reads, so any change makes the recordings of every case that searched
stale. The owner decides about that.

## Result on 2026-12-30

**The settings stay as they are**, and no recording is stale. The table is in
[retrieval-experiments.md](../retrieval-experiments.md).

- With the agent's queries, the current setting finds everything in 46 of 48 development cases (96%,
  interval 86% to 99%). A gain of 8 cases was impossible, so by rule 4 no setting could pass.
- 6 passages, 8 passages and whole documents each gain one case and lose none, for 1.5 to 2 times as
  much text. One case is too small a difference to trust.
- 3 passages and a cut-off of 0.35 lose nothing with the agent's queries, but they lose cases with the
  customers' own words. Rule 3 excludes them.
- The search is rarely why a case fails. Of the 37 failed development cases that need a policy, 33 have
  a retrieved document that is not cited. In 5 a document was not retrieved, and in 3 of those the
  agent never searched.

The held-out numbers of the current setting were computed with the baseline, before the experiments ran.
The rule was already written, and no other setting was run on held-out cases.

## Consequences

- A change of the search needs a new retrieval baseline, and new recordings of the agent as well.
- The agent's queries are fixed. With other passages, the model might have searched again.
- Ragas brings about 50 packages into the development environment, not into the agent. It also keeps a
  random user id in a file in the user's data folder, even with telemetry off. It sends nothing.
