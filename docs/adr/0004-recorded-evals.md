# ADR 0004: recorded evaluation runs

- Status: Accepted
- Date: 2026-12-29

## Context

A full live run takes hours on the development computer, and pull request checks make no live model
calls. The checks still have to run on real answers of the real model.

## Decisions

### Record at the HTTP request

`RecordedGateway` in `gateway.py` replaces only the call to Ollama. The key is a hash of the request
body: model, messages, tools, every option and the embedding input. The only field left out is how
long the model stays loaded. So a change of the prompt, a tool or an option cannot replay an old
answer. The database, the tools and the rules run for real in a replay.

- **Replay has no HTTP client**, so it cannot call a model. A call without a recording stops the case.
- **One file per case** in `data/recordings/`, with fault runs in a folder per fault. A complete case
  drops the recordings it did not use, so answers to an older prompt do not pile up.
- **`models.json` holds the digest of each model.** Recording with another build stops, because one
  baseline must not mix two models.
- **Every call is saved at once**, so an interrupted recording continues at the next call.

### Not run is a result of its own

A crash, a timeout, a lost connection or a missing recording gives "not run". It counts as neither a
pass nor a failure and is in no rate. These errors are kept apart from `ModelError` on purpose: the
agent handles that one inside a tool, and the case would be graded on a broken conversation.

A timeout or an error from Ollama is saved too, so a case that never works does not block the
baseline. `record` tries it again.

### The baseline is a list of results, not a rate

`results/baseline.json` has one result per check per case. A pull request is blocked if a check that
passed does not pass now, a recording is missing, a case is not in the baseline or the other way
round, or the report does not fit the results. Known failures are printed and do not block. Only
`evals.py baseline` writes the file.

A rate would hide a new failure behind an unrelated improvement.

## Consequences

- **A change of the prompt, tools or policies needs new recordings** before the pull request can pass.
  That is hours of computer time if it touches every case.
- **A wrong refund amount changes the tool result, and so the next request.** Then the pull request
  fails with a missing recording and not with a failed check. The fault recordings prove that the
  check itself also catches it.
- Replay shows that the code around the model still works with the same answers. It cannot show that
  the model would answer the same today. The nightly run is a small look at that.
- Each case is recorded once. The baseline says nothing about how much answers vary.

## First nightly run

The first nightly run on GitHub was on 2026-12-30, with the same model digests, temperature 0 and seed
0 as the recordings. On its 10 cases, three differed from the baseline:

| Case | Baseline | Nightly on GitHub |
|---|---|---|
| `policy-01` | Failed | Passed |
| `unanswerable-01` | Failed | Passed |
| `consistency-08` | Failed: refused the refund | Failed: issued $100 for 2 kettles, and the customer asked for 1 |

- **The cause is not confirmed.** A fixed seed and temperature 0 did not give the same replies on the
  two computers. Nobody has tested why.
- `consistency-08` is worse than its verdict shows. Paying too much and refusing are both "failed", so
  a comparison of verdicts alone does not list it.
- The nightly report now lists every check whose verdict differs from the baseline. Below that, it
  lists the checks that failed both times for another reason. Neither blocks anything.
- 3 of 10 (95% Wilson interval 11% to 60%) is too small a sample to say how often this happens.

## What the code checks cannot see

- **Language** is decided by counting frequent words. A reply with almost none of them fails.
- **Forbidden values** are exact text. "Sixty days" is not found by "60 days".
- **"I don't know"** may be anywhere in the last reply. The prompt asks for it at the start.
- **Expected facts and forbidden statements** compare meaning. They are listed as not judged.
