# ADR 0003: agent design

- Status: Accepted
- Date: 2026-12-29

## Context

The agent answers policy questions from the documents and handles orders through the tools from
[ADR 0002](0002-store-and-tools.md). It runs on a small local model that makes mistakes, and later
phases must be able to grade what it did.

## Decisions

### One gateway for every model call

All chat and embedding calls go through `gateway.py`. Tests use a scripted fake, and Phase 3 will add
recording and replay in the same place.

The context is set to 16,384 tokens, and Ollama is told not to cut a prompt that is too long. By
default it silently drops the oldest messages. In a trial with a 2,048 token context, the model then
answered from the wrong message. Now a prompt that does not fit is an error, and so is a reply that
stops at the output limit.

### Policy search

- **One passage per section** of a document. They are short, and each one covers one topic.
- **The database query filters** by status and audience. Superseded and internal documents are stored
  too, but the agent cannot get them by asking.
- **Embedding model: `embeddinggemma-2:270m`** (303 MB, text only). On ten questions written before
  the first search, the right passage was first for 9 and in the top 4 for 10. The larger
  `qwen3-embedding:0.6b` (639 MB) had 8 and 10. Ten questions cannot separate the two models (95%
  Wilson interval for 10 of 10: 72% to 100%), so the smaller one was chosen.
- There are 13 passages and 11 of them can be found, so a top 4 result is not hard to reach here.

### The agent loop

LangGraph runs two steps in turn: the model, then the tools it asked for.

- **Identity and date come from the session.** No tool has an argument for them, and an unexpected
  argument is an error. The model never sees the customer id, name or email address.
- **Language:** the prompt asks for the customer's language, English or Spanish. The policies are in
  English only. The fallback answer is written by code, so it is in both languages.
- **Limits:** 6 tool calls or 2 tool errors per customer message. After that the model gets no tools
  and must answer, which ends every loop.
- **Tool errors:** the model gets a short message. The full error is only in the trace.
- **Citations are checked by code.** An id that was not retrieved in the conversation is removed from
  the answer and listed in the trace. `[document_id: x]` is read as `[x]`. This proves that the
  document was retrieved, not that it supports the sentence. An answer without any citation is not
  blocked.
- **Text from tools is marked as data** with `<data>` tags, and the prompt says not to follow it. Text
  inside cannot close the tag. This lowers the risk of prompt injection but does not remove it. The
  real protection is in the tools: they check the owner, the rules and the approval limit.
- **Every answer has a trace**: passages, tool calls with arguments and results, model calls, timings
  and the model's text before code changed it.

LangGraph includes LangSmith, which can send traces to an outside service if the computer is set up
for it. The agent switches that off for its own runs.

### No web API yet

Nothing needs one. The evaluation suites call the agent from Python, where they can pass a session, a
date and planted faults, and read the trace. A web API would add sign-in, sessions and errors to
build and test, without making the agent easier to evaluate. It can be added around `Agent` later.

## Consequences

- The conversation is kept in memory and is lost when the program stops.
- If a model call fails after a refund was saved, the refund stays, but the conversation does not
  mention it. Asking again cannot pay twice.
- Tests with a fake model prove the code around the model. They say nothing about its answers.

## Known failures

Found by `scripts/sample_tasks.py` on 2026-12-29 and left unfixed until Phase 3 can measure them:

- The agent sometimes answers a policy question without citing a document (run 2: 30-day return
  window, correct answer, no citation).
- After the reply-language change (one run, 2026-12-29), the agent cited no document for the return
  window and said "I don't see any information" instead of "I don't know". Phase 3 measures both.
