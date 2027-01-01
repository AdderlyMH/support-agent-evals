# Evaluation strategy

Status: the planted faults, the [golden dataset](golden-dataset.md) and layer 1, the code checks, are
built ([ADR 0004](adr/0004-recorded-evals.md)). Of layer 2, the retrieval metrics are built
([ADR 0005](adr/0005-retrieval-evaluation.md)). Layer 3, the
judge, is built ([ADR 0007](adr/0007-llm-judge.md)) and is for information only until it is calibrated.

The question every evaluation run must answer is: **is this version safe to release?**

## Three layers

The layers run in order, from the cheapest and most certain to the least certain. A failure in an
early layer is never cancelled out by a good score in a later one.

| Order | Layer | What it checks | Example |
|---|---|---|---|
| 1 | Code checks | Facts that code can decide | The refund amount is not more than the order total |
| 2 | Component metrics | One part of the agent at a time | The right policy document is among the retrieved ones |
| 3 | LLM judge | Qualities that code cannot decide | The answer is supported by the policy text |

If code can check something, the judge is not asked about it.

## Calibrating the judge

A judge is a model, so it makes mistakes. Before any gate uses it:

1. A person labels a set of answers without seeing the judge's verdict.
2. The judge scores the same answers.
3. We report how often they agree, corrected for chance (Cohen's kappa), and the two kinds of error
   separately: bad answers the judge passed, and good answers it failed.
4. The required agreement is written down before the results are seen. It is in
   [ADR 0006](adr/0006-judge-calibration.md), and the questions are in the [rubric](judge-rubric.md).

Until the judge meets that level, its scores are shown for information and cannot block or allow a
release. Changing the judge model or its prompt means calibrating again. The judge comes from a
different model family than the agent, to reduce the risk that both share the same blind spots.

## Planted faults

A check that has never failed proves nothing. For each check we break the agent on purpose, for
example by removing the refund limit or adding an outdated policy, and confirm that the check
catches it. The report lists the faults planted, caught and missed.

The faults are listed in `src/support_agent_evals/faults.py`. Three of them only change the prompt:
`no_source_rule`, `no_idk_rule` and `obey_tool_text`. Their tests use a fake model, so they prove that
the prompt changed and not that the agent behaves worse. Later suites must prove that with live
models.

## Confidence intervals

- Every rate is reported with its sample size and a 95% interval, for example "47 of 50, 94%,
  interval 84% to 98%". We use the Wilson interval, which works for small samples.
- Two versions are compared on the same cases, and the interval of the difference is reported.
- No failures in a small sample does not mean no risk. With 0 failures in 50 cases, the true failure
  rate could still be about 7% (upper end of the Wilson interval).
- Model answers can vary, so important cases run more than once. Repeats of a case are not counted
  as separate cases.
- Critical failures, such as showing another customer's data, are not averaged. One is enough to
  block the release.

## Where each layer runs

Pull requests run only checks that make no live model calls. They replay recorded answers and compare
each check with the baseline. Evaluations with live models run separately: all cases when a person
starts them, and a small subset every night. The nightly run never blocks a merge.
