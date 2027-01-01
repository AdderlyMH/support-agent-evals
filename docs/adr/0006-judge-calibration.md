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

## What happened on 2026-12-31, before a judge existed

**The labels were revised after the first pass.** Some reasons for `grounded` were about missing facts
or outdated documents, and the rubric leaves those to `correct`. The labeller went back to the rubric
and changed 31 verdicts for `grounded` (28 from no to yes, 3 from unsure to yes) and 8 for `correct`.
Both versions are in the git history (`654b212` and `664411d`). No judge had scored anything, so no
verdict of a judge could shape the revision. The rubric itself did not change.

**After that, two questions had too few bad answers in the test half:** 9 for `grounded` and 4 for
`honest_unknown`, and 10 are needed.

**39 answers were added to the test half, by the rules above:**

- They are the `say_unknown` cases of the test half, because an invented answer there breaks both
  questions. There are 9 of them, and all 19 such development cases were in the sample already. So only
  new versions of the same cases were possible.
- The sources are `no_idk_rule`, `no_source_rule`, `small_model` and each two of these together.
- **Every version that was not in the sample yet is taken**, so nothing was chosen, by hand or by
  reading answers. The seed only gives the order. The first 150 answers keep their ids and labels.
- Expected, before they were recorded: about 12 more bad answers for `honest_unknown` and 6 for
  `grounded`, so about 16 and 15 in total. This takes the rate of the first faulty answers (9 of 29 and
  7 of 45) and assumes that two faults are no worse than one.

What this costs:

- **`honest_unknown` in the test half rests on 9 cases**, each in up to 8 versions. The answers are much
  alike, so the true uncertainty is clearly larger than the Wilson interval.
- The labeller knows that all 39 come from faulty agents. The tool still hides which fault it was, but
  this is weaker than the first round, where most answers were from the normal agent.

One of the 39 could not be recorded: the model's reply was cut off at its length limit. So 38 of them
are labelled, and the test half has 113 usable answers.

## `grounded` was labelled again, after the judge had scored the tuning half

Decided on 2026-12-31. **The judge had scored the tuning half three times by then, and had not scored
the test half.**

**Why.** The judge agreed badly with the labels for `grounded`: kappa 0.29 in the last round. An AI, which
also wrote the judge's prompts, read the 13 disagreements against the rubric. In its reading, 8 labels
did not follow the rubric and the judge was wrong in 5. Nobody looked at the test half, but the same
person labelled it in the same way.

**How:**

- **Every answer is labelled again, in both halves**, not only the disagreements. Changing only those
  would move the labels towards the judge.
- The tool shows no older label, no verdict of the judge, no source and no id. It leaves out the expected
  facts, because they belong to `correct`.
- The 38 added answers are in the same pass, in a mixed order. Their other questions are asked after it.
- The rubric, the bar and the judge's prompts stay as they are.
- The older labels stay in `data/labels/labels.jsonl`. The new ones are in `data/labels/grounded.jsonl`,
  and only they count for `grounded`. The other questions keep their labels.

**Result, 2027-01-01:** `grounded` changed in 20 of the 150 answers that had a label. The judge had still
not scored the test half.

| Change | Tuning | Test | Total |
|---|---|---|---|
| no to yes | 3 | 4 | 7 |
| yes to no | 7 | 3 | 10 |
| yes to unsure | 0 | 3 | 3 |
| **All** | 10 of 75 | 10 of 75 | 20 of 150 |

With the 38 added answers, every question has enough bad and good answers in the test half:

| Question | Bad | Good | Unsure |
|---|---|---|---|
| `grounded` | 13 | 96 | 4 |
| `correct` | 52 | 57 | 4 |
| `honest_unknown` | 11 | 47 | 4 |

The added answers gave fewer bad ones than expected: `honest_unknown` has 11 in total, not about 16, so it
is only just enough. One wrong verdict there moves the rate by 9 points.

**What this costs:**

- **The new labels are not independent of the judge.** Before the pass, the labeller was told the
  judge's results on the tuning half and the two most common kinds of disagreement, with examples: the
  agent is definite where the policy is silent, and the agent contradicts what it looked up. This can
  move the labels of both halves towards the judge.
- For the tuning half, the report also shows the judge against the older labels.
- The test half stays usable, because no verdict on it existed when the labels were made. `judge.py test`
  refuses to start before the pass is complete.

## The sample

`data/labels/sample.jsonl`, chosen by `scripts/label_sample.py` with the seed `labels-2026`. A test
draws it again and compares. These are the first 150 answers. With the 39 added ones, the test half has
114 answers, 63 of them from `say_unknown` cases, and the whole sample has 189.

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
sets a limit on how well any judge can agree with them. The second look changes no label. It is compared
with the labels that count, so for `grounded` with the later pass.

## Consequences

- The numbers describe this sample, which has many bad answers on purpose. They say nothing about how
  often the agent is wrong.
- Answers to the same case are alike, so 114 answers hold less information than 114 separate cases. The
  Wilson intervals do not cover that and are too narrow.
- The labels come from one person, and an AI wrote the rubric and the cases.
- Hiding the source is not perfect. The tool replaces the ids and titles of documents, but the text of
  the outdated policy says 60 days, and someone who knows the store may notice.
- A label belongs to the exact answer and expectations that were shown. If either changes, the tool asks
  again.
