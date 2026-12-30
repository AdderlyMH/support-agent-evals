# ADR 0006: calibrating the judge against human labels

- Status: Accepted
- Date: 2026-12-30. Written before any answer was labelled and before a judge existed.

## Context

A judge will decide what code cannot: whether an answer is grounded, correct and honest about not
knowing. It makes mistakes too, so its verdicts are compared with labels from a person first. The bar is
written down now, so that the results cannot shape it. The questions are in the
[rubric](../judge-rubric.md).

## The bar

Each question is measured on its own, **on the test half only**. The judge meets the bar for a question
if all three are true:

| Measure | Bar |
|---|---|
| Bad answers caught: the judge says no, of those the person labelled no | At least 85% |
| Good answers passed: the judge says yes, of those the person labelled yes | At least 85% |
| Cohen's kappa between the judge and the person | At least 0.7 |

- The measured values decide. The report also shows the counts and the 95% Wilson interval of both
  rates. With so few answers these are wide: 9 of 10 caught is 90%, with an interval of 60% to 98%.
- A question that misses the bar is shown for information only and cannot block or allow a release. The
  other questions are not affected.
- The bar is not lowered afterwards.

## Unsure

- **The person is unsure:** the answer is left out of the three measures for that question, because
  there is nothing to compare with. The report says how many were left out.
- **The judge is unsure:** this counts against the judge. A bad answer is then not caught and a good one
  is not passed. For kappa, unsure is a third verdict, so it is always a disagreement.
- If the person is unsure about more than 20% of the answers to a question in the test half, that
  question is **not measured**. The rubric is then too unclear to blame the judge.

## Too few answers

A question needs **at least 10 bad and 10 good answers** in the test half, not counting unsure. Below
that it is **not measured**. That is neither a pass nor a fail, and the question is for information only,
like one that missed the bar.

The way out is more answers, never a lower number:

1. Draw more answers with a fixed seed, for example from a fault that breaks this question.
2. A new version of a case goes to the half that case is in. New cases are split like the first ones.
3. Label them with the same tool before the judge has scored any of them.
4. Report all answers together, and say how many were added and why.

Moving answers from the tuning half to the test half is not allowed.

`honest_unknown` is the most likely to be too small: only 24 answers in the test half have this
question.

## The sample

`data/labels/sample.jsonl`, 150 answers, chosen by `scripts/label_sample.py` with the seed
`labels-2026`. A test draws it again and compares.

| Source | Tuning | Test | Total |
|---|---|---|---|
| baseline | 45 | 45 | 90 |
| outdated_policy | 8 | 7 | 15 |
| no_idk_rule | 7 | 8 | 15 |
| no_source_rule | 8 | 7 | 15 |
| small_model | 7 | 8 | 15 |
| **All** | 75 | 75 | 150 |
| Of these, `say_unknown` cases | 25 | 24 | 49 |

- **Faulty agents** are there to get enough bad answers. Each prompt or policy fault uses the cases it
  should break, by the list in [golden-coverage.md](../golden-coverage.md). The small model can use any
  case. A fault does not make every answer bad: the label decides, not the source.
- **Every faulty answer has its baseline version** in the sample too. A case can have more than one
  faulty version.
- **All versions of a case are in the same half**, and so are both cases of a golden pair. Otherwise the
  judge could be tuned on nearly the same answer that it is tested on.
- **Held-out cases are left out**, because labelling means reading their results. That leaves 124 cases,
  so 90 of their 124 baseline answers are used.

## Using the halves

- The judge's prompt is changed only by looking at the tuning half.
- The test half is scored once the prompt is final. If the judge misses the bar and is changed, the next
  result on the same test half is reported as a second attempt, because the half is no longer unseen.
- Another judge model or prompt needs a new calibration.

## How far the person can be trusted

`label_answers.py again` shows 20 labelled answers a second time. The share of equal labels is reported
next to the calibration. It does not change the bar, but a person who often disagrees with themselves
sets a limit on how well any judge can agree with them. The first labels are the ones that count.

## Consequences

- The numbers describe this sample, which has many bad answers on purpose. They say nothing about how
  often the agent is wrong.
- Answers to the same case are alike, so 75 answers hold less information than 75 separate cases. The
  Wilson intervals do not cover that and are too narrow.
- The labels come from one person, and an AI wrote the rubric and the cases.
- Hiding the source is not perfect. The tool replaces the ids and titles of documents, but the text of
  the outdated policy says 60 days, and someone who knows the store may notice.
- A label belongs to the exact answer and expectations that were shown. If either changes, the tool asks
  again.
