# ADR 0001: model choice

- Status: Accepted
- Date: 2026-12-29
- Benchmark numbers: full run on 2026-12-29, raw results in `results/bench/2026-12-29.json`.

## Context

The project needs two models: one that runs the support agent, and one that judges its answers. They
should come from different model families, because a judge from the same family may share the agent's
mistakes and not notice them.

The development computer has an AMD Ryzen 5 7535HS, 30.8 GB of RAM and only integrated graphics.
Ollama runs the models on the CPU there, so speed matters.

## Options

| Model | Family | Runs on | Download size |
|---|---|---|---|
| qwen3.5:4b | Qwen (Alibaba) | This computer | 3.3 GB |
| qwen3.5:9b | Qwen (Alibaba) | This computer | 6.6 GB |
| gemma4:12b | Gemma (Google) | This computer | 8.0 GB |
| gemini-3.5-flash-lite | Gemini (Google) | Google API | None |

Gemma and Gemini both come from Google, so this project does not treat them as independent families.
Any pair of agent and judge must therefore include one Qwen model.

## Benchmark numbers

| Model | First token (s) | Tokens/s | Correct tool | Correct arguments | Valid JSON | Failed calls |
|---|---|---|---|---|---|---|
| qwen3.5:4b | 28.73 | 10.5 | 9/10 | 7/8 | 5/5 | 0 |
| qwen3.5:9b | 51.64 | 5.8 | 9/10 | 7/8 | 5/5 | 0 |
| gemma4:12b | 87.69 | 4.4 | 10/10 | 8/8 | 5/5 | 0 |
| gemini-3.5-flash-lite | 1.69 | 283.8 | 10/10 | 8/8 | 5/5 | 0 |

Speed is the median of 2 runs. Gemini returned no 429. Full notes are in
[model-benchmark.md](../model-benchmark.md).

## Decision

- **Agent: qwen3.5:4b.** It meets rule 1, including no tool call on the two prompts that need none.
  It was nearly twice as fast as qwen3.5:9b with the same scores, and has no request limits.
- **Judge: gemini-3.5-flash-lite.** It meets rule 4. It is from a different family and does not use
  this computer's CPU. It receives synthetic data only.
- **Fallback judge: gemma4:12b**, if the API becomes unavailable. It would need its own calibration.

## Consequences

- A full run of about 150 cases is estimated at 6 hours, assuming about 3 agent calls per case. This
  is not measured. Full runs happen overnight, and pull request checks use recorded responses.
- The judge depends on an outside service whose limits can change (R10 in the
  [risk register](../risk-register.md)).

## Rules for confirming or changing it

These were written before the full run, so that the results cannot shape them:

1. Keep qwen3.5:4b as the agent if it gets at least 9 of 10 tools, 7 of 8 arguments and 5 of 5 valid
   JSON replies, and calls no tool on the two prompts that need none.
2. If it does not, apply the same rule to qwen3.5:9b.
3. If neither passes, do not lower these numbers. Record the failure here and look at other models.
4. Keep Gemini as the judge if it returns 5 of 5 valid JSON replies and no 429. Otherwise consider
   gemma4:12b.

The samples are small: even 10 correct of 10 is compatible with a true rate of about 72% (95% Wilson
interval). The benchmark can rule out a poor model but cannot prove a good one. It also does not
measure judging quality, which is what calibration is for.
