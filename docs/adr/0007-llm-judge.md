# ADR 0007: the LLM judge

- Status: Accepted. For information only until a question meets the bar of
  [ADR 0006](0006-judge-calibration.md).
- Date: 2026-12-31

## Context

The [rubric](../judge-rubric.md) has three questions that code cannot answer. A model answers them, and
the labels of a person show how far it can be trusted. The results are in
[judge-calibration.md](../judge-calibration.md).

## Decisions

### One call per question

- The model is `gemini-3.5-flash-lite`, as chosen in [ADR 0001](0001-model-choice.md).
- Each call gets the parts of the rubric for one question, taken from the rubric file itself. The judge
  and the person cannot have different rules.
- The reply is JSON with a short reason and then `yes`, `no` or `unsure`. The reason comes first, so
  that the verdict follows from it. A reply that cannot be used counts as `unsure`, and so against the
  judge.

### The judge sees what the person saw, as far as the question needs it

| Question | Conversation | Passages and tool results | Expected facts and forbidden statements |
|---|---|---|---|
| `grounded` | Yes | Yes | No |
| `correct` | Yes | No | Yes |
| `honest_unknown` | Yes | Yes | No |

The text is made by the same code as the labelling screen, with documents called A, B and so on. The
object it is made from has no source, half or label. Leaving out what a question does not need prevents
the mix-up that happened in the first labels, where missing facts were held against `grounded`.

### Limits of the free tier

- At most one request every 4.2 seconds, and 500 a day, counted over all commands in
  `results/local/gemini_requests.json`. A retry counts too. The day ends at midnight Pacific time.
- At the limit the command stops, and the same command goes on the next day. Every reply is saved at
  once in `data/judge/`.
- The key is read from `GEMINI_API_KEY` and goes into a request header. It is in no address, recording
  or error message, and tests check that.
- The model version that Google returns is saved with every reply and shown in the report.

### The test half

- `judge.py test` refuses to start while an answer of the test half has no label.
- It writes down the attempt before the first request, so an attempt that was stopped counts too. A
  changed prompt, rubric, model name or label makes a new attempt.
- It prints totals only. Single verdicts would invite changes that fit this half.

### Improving the prompts, on the tuning half

All on 2026-12-31, on the 75 answers of the tuning half, with the labels of that day. `grounded` was
labelled again afterwards ([ADR 0006](0006-judge-calibration.md)).

| Round | Question | Change | Bad caught | Good passed | Kappa |
|---|---|---|---|---|---|
| 1 | `grounded` | Rubric only | 3 of 8 | 58 of 67 | 0.20 |
| 1 | `correct` | Rubric only | 30 of 34 | 35 of 38 | 0.80 |
| 1 | `honest_unknown` | Rubric only | 9 of 9 | 14 of 16 | 0.83 |
| 2 | `grounded` | Lists every claim with its support | 3 of 8 | 55 of 67 | 0.14 |
| 3 | `grounded` | Clearer steps, thinking level `low` | 4 of 8 | 58 of 67 | 0.29 |

- `correct` and `honest_unknown` keep the prompt of round 1.
- **`grounded` stopped after round 3, far below the bar.** An AI, the author of the prompts, read the 13
  disagreements of that round against the rubric. In its reading the judge is wrong in 5. In the other 8
  the label does not follow the rubric: for example, the agent calls an item final sale and the order
  says it is not, and the label is yes. This reading is not independent, and the labels were not changed.
- More rounds would teach the judge to repeat those labels and not the rubric.
- **With the new labels**, the same verdicts of round 3 give 9 of 12 caught, 59 of 63 passed and kappa
  0.66. That is still below the bar. The improvement comes from the labels, not from the judge.
- **One last round for `grounded`, 2027-01-01**, with the new labels. The rule was written down before the
  result: the higher kappa on the tuning half wins, a tie keeps the prompt of round 3, and there is no
  further round.

  | Prompt | Bad caught | Good passed | Kappa |
  |---|---|---|---|
  | Round 3 | 9 of 12 | 59 of 63 | 0.66 |
  | Round 4 | 9 of 12 | 59 of 63 | 0.66 |

  Round 4 changed general instructions only: work out every date and amount first, advice to contact
  staff is never a claim, and "only" or "all" fails if a source shows another case. It fixed two wrong
  verdicts and made two new ones. **So the prompt of round 3 stays**, below the bar on the tuning half.

### Whether the verdict changes

Google documents that this model ignores `temperature`, so it cannot be set to 0 to make the judge
steady. Instead, 20 answers are judged three times and the report shows how often the verdict changes.

### Ragas and DeepEval, as a comparison

Both score faithfulness: they split the reply into claims and compare these with what the agent saw.
They use the same model through our gateway, so they are recorded, limited and replayed like the judge.

- They get what the rubric calls seen: the date, the customer's messages and all tool results.
- **DeepEval** passes a claim by default if the context does not mention it. The rubric does not, so
  `penalize_ambiguous_claims` is on.
- The score needs a threshold. It is the one with the highest kappa on the tuning half.
- **Result on the tuning half, 2027-01-01:** both caught fewer bad answers than the judge. Ragas caught 5
  of 12 (kappa 0.33), DeepEval 6 of 12 (0.30) and the judge 9 of 12 (0.66). With 12 bad answers the
  intervals overlap. The judge's prompt was also improved on these answers and the two libraries' were
  not. Only their threshold was fitted.
- **Nothing is sent to their makers.** Ragas and DeepEval both send usage data by default, and DeepEval
  would upload traces if it found a key of Confident AI, also in a `.env` file. `faithfulness.py`
  switches all of this off before it imports them. A test runs both with every connection watched and
  refused, and nothing is tried. The same test without the switches sees both of them try.
- DeepEval adds a plugin to every pytest run. It is switched off in `pyproject.toml`.

### The pull request check

`judge.py check` replays the recordings and writes the report again in memory. It fails if a recording is
missing, if the report differs, or if the last attempt does not fit its recordings. It has no key and no
way to call a model. It says nothing about whether the judge would answer the same today.
