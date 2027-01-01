# support-agent-evals

A small customer-support agent for a fictional online store, and the evaluation system that decides
whether a new version is safe to release. It is a portfolio project about AI quality assurance, so
the evaluation system is the main part and the agent is the thing being tested.

## Status

**Phase 4: retrieval.** The 154 golden cases run through the agent and are graded by code. The policy
search is also scored on its own. Code cannot tell whether a reply is true, so passing these checks
does not mean that an answer is right.

| Part | Status |
|---|---|
| Python project, linting, types, tests, CI | Built |
| Model benchmark | Built, full run done on 2026-12-29 ([results](docs/model-benchmark.md)) |
| Evaluation strategy, risk register, limits | Written |
| Store: policy documents, refund rules, synthetic orders, database | Built |
| Order and refund tools | Built |
| Support agent: answers from policy documents (RAG), uses the tools | Built, not evaluated yet |
| Planted faults | 9 of 9 built. For the three prompt faults, only the prompt change is tested |
| Golden dataset: 154 cases, 30 of them held out ([coverage](docs/golden-coverage.md)) | Reviewed by one person |
| Code checks on agent runs, replayed on every pull request | Built |
| Nightly live run of 10 cases | Built. The first run on 2026-12-30 differed from the baseline in 3 cases ([ADR 0004](docs/adr/0004-recorded-evals.md)) |
| Retrieval metrics, checked on every pull request | Built ([results](docs/retrieval.md)) |
| Component metrics for tool use | Planned |
| Rubric, sample and tool for labelling answers by hand | Built. All 188 usable answers are labelled, `grounded` twice ([ADR 0006](docs/adr/0006-judge-calibration.md)) |
| LLM judge, calibrated against human labels | Built, for information only. The test half is not scored yet ([results](docs/judge-calibration.md)) |
| Release gate and report | Planned |

## Set up

You need [uv](https://docs.astral.sh/uv/), which installs Python 3.13 if it is missing, and Docker
for the database.

```shell
uv sync --locked
docker compose up -d --wait
uv run python scripts/reset_db.py
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

- `scripts/reset_db.py` deletes the store's data and loads `data/seed.json` again. The database tests
  and the sample tasks do the same, so do not run them while you use the database for something else.
- `uv run pytest -m "not db"` runs only the tests that need no database.
- The database listens on `127.0.0.1:5434`. Set `DATABASE_URL` to use another one.
- `docker compose down` stops the database. Add `-v` to delete its data as well.

The tests use fake model responses and synthetic data. They need no model and no key.

## Try the agent

You need the database and [Ollama](https://ollama.com/). Download the models once:

```shell
ollama pull qwen3.5:4b
ollama pull embeddinggemma-2:270m
```

Chat as one of the synthetic customers (`CUS-01` to `CUS-10`). The date is 2026-06-30, which fits
the orders. Add `--trace` to see everything the agent did.

```shell
uv run python scripts/chat.py --customer CUS-03
```

Run the sample tasks. Each one is checked by code, and its trace is saved in `results/local/`.
Without a dedicated GPU, expect about a minute for each task.

```shell
uv run python scripts/sample_tasks.py --task policy_question
uv run python scripts/sample_tasks.py
```

`uv run python scripts/try_search.py` shows which passages the policy search finds for ten questions.

## Review the golden cases

The tool shows one pending case at a time, with the order and the policy text it relies on. Each
answer is saved at once, so you can stop at any time. It needs no database and no model.

```shell
uv run python scripts/review_cases.py
```

[How cases are written and reviewed](docs/golden-dataset.md) explains the fields.

## Run the evaluation

This needs the database. It deletes and reloads the store data, so do not run it together with the
tests. Only `record` needs Ollama.

```shell
uv run python scripts/evals.py record     # live, all cases and the fault cases, 2 to 3 hours
uv run python scripts/evals.py baseline   # replays them, writes the baseline and the report
uv run python scripts/evals.py check      # what every pull request runs
```

- **`record`** saves each reply at once in `data/recordings/`. Stop it at any time and run the same
  command to continue. It calls the model only for what is missing. To record a case again, delete
  its file.
- **`baseline`** writes `results/baseline.json` and `docs/baseline.md`. It refuses if a recording is
  missing. Run it only when you have decided that the new results are the ones to compare with.
- **`check`** fails if a check that passed in the baseline does not pass now, or if a recording is
  missing. Known failures are listed and do not block.
- Run fewer cases with `--case task-01`, `--group task` or `--split development`. The first two can
  be repeated.
- The full trace of each case is in `results/local/evals/`.

After a change of the prompt, the tools or a policy, the old recordings no longer fit. Run `record`
again, look at what changed, and then run `baseline`. [ADR 0004](docs/adr/0004-recorded-evals.md)
explains why.

## Score the policy search

This needs the database, and only `record` needs Ollama. It uses the embedding model and never the chat
model.

```shell
uv run python scripts/retrieval.py check         # what every pull request runs
uv run python scripts/retrieval.py baseline      # writes the baseline and docs/retrieval.md
uv run python scripts/retrieval.py experiments   # compares other settings
uv run python scripts/retrieval.py record        # embeds what is missing, under a minute
```

`check` fails if a case finds less than in `results/retrieval_baseline.json`, or if a superseded or
internal passage comes back. After new recordings of the agent, or a new baseline of `evals.py`, run
`baseline` here too, because the report explains the failures of that baseline. A changed policy needs
`record` first.

## Label answers by hand

The labels are what the LLM judge will be compared with. Read the [rubric](docs/judge-rubric.md) first.

```shell
uv run python scripts/label_sample.py record    # live, records the answers of faulty agents
uv run python scripts/label_answers.py grounded # first `grounded`, for every answer
uv run python scripts/label_answers.py          # then the other questions
uv run python scripts/label_answers.py again    # label 20 of them a second time
```

- **`record`** needs the database and Ollama with `qwen3.5:4b`, `qwen3.5:2b` and
  `embeddinggemma-2:270m`. It deletes and reloads the store data. The 39 added answers need roughly 18
  minutes in the models, estimated from the time of the same cases in the baseline. Stop it at any time
  and run it again to continue.
- **`label_answers.py grounded`** needs neither. It asks one question for every answer, in a mixed order,
  and shows no older label. At the end it says how many verdicts changed.
- **`label_answers.py`** then asks the other questions, only for answers without a label. Use
  `--id answer-012` to change one answer.
- Both save each answer at once in `data/labels/`. Type `b` to go back and `q` to stop, and run the same
  command to continue.
- **`again`** hides your first labels and then reports how often both are the same. Wait a few days
  before you use it, so that you do not remember them.

## Judge the answers

`plan`, `report` and `check` call no model. The others need `GEMINI_API_KEY` in your shell.

```shell
uv run python scripts/judge.py plan           # how many requests are left, and on how many days
uv run python scripts/judge.py tuning         # tuning half, for improving the prompts
uv run python scripts/judge.py extras         # the same answers three times, and longer answers
uv run python scripts/judge.py compare        # Ragas and DeepEval, tuning half
uv run python scripts/judge.py test           # test half, only when the prompts are final
uv run python scripts/judge.py compare-test   # Ragas and DeepEval, test half
uv run python scripts/judge.py report         # writes docs/judge-calibration.md
uv run python scripts/judge.py check          # what every pull request runs
```

- They keep to 15 requests a minute and 500 a day. At the daily limit they stop. Run the same command
  the next day, after midnight Pacific time, and it asks only for what is missing.
- **`test`** refuses to start while an answer of the test half has no label. It counts attempts.
- After new labels or new recordings, run `report`, or the pull request check fails.
- [ADR 0007](docs/adr/0007-llm-judge.md) explains the design.

## Run the model benchmark

Nothing here needs an AI assistant. The script measures, scores and writes the table by itself.

1. Install [Ollama](https://ollama.com/), start it, and download the models:
   `ollama pull qwen3.5:4b`, `ollama pull qwen3.5:9b`, `ollama pull gemma4:12b`.
2. Optional: set `GEMINI_API_KEY` in your shell to include Gemini. The script does not read `.env`.
   Without a key, Gemini is skipped.
3. Prepare the computer, because this changes the speed results:
   - Plug in the charger and stop the computer from going to sleep.
   - Pause file syncing (such as OneDrive) and close the browser and other heavy programs.
   - Aim for at least 10 GB of free RAM and a CPU that is almost idle before you start.
4. Send one prompt to a local model and one to Gemini. Both should end with
   `correct_tool=True correct_arguments=True`:

   ```shell
   uv run python scripts/bench_models.py --smoke
   uv run python scripts/bench_models.py --smoke gemini-3.5-flash-lite
   ```

5. Run everything once, and leave the computer alone until it prints `wrote ...`:

   ```shell
   uv run python scripts/bench_models.py
   ```

   Without a dedicated GPU this can take more than half an hour. Results are saved only at the end,
   so stopping early loses them. Lines that say `failed` are recorded, and the run continues.
6. Read [docs/model-benchmark.md](docs/model-benchmark.md). Raw results are in
   `results/bench/<date>.json`. A second run on the same day replaces the first.
7. Copy the table into [ADR 0001](docs/adr/0001-model-choice.md) and apply the rules written there.

## Documents

- [Evaluation strategy](docs/evaluation-strategy.md)
- [Risk register](docs/risk-register.md)
- [Store rules: when a refund is paid](docs/store-rules.md)
- [Golden dataset: how cases are written and reviewed](docs/golden-dataset.md)
- [Golden dataset: coverage](docs/golden-coverage.md)
- [Retrieval: results](docs/retrieval.md) and [experiments](docs/retrieval-experiments.md)
- [Rubric: how an answer is labelled](docs/judge-rubric.md)
- [Judge calibration: results](docs/judge-calibration.md)
- [Limits: what this project does not prove](docs/limits.md)
- [Model benchmark](docs/model-benchmark.md)
- [ADR 0001: model choice](docs/adr/0001-model-choice.md)
- [ADR 0002: store and tools](docs/adr/0002-store-and-tools.md)
- [ADR 0003: agent design](docs/adr/0003-agent-design.md)
- [ADR 0004: recorded evaluation runs](docs/adr/0004-recorded-evals.md)
- [ADR 0005: retrieval evaluation](docs/adr/0005-retrieval-evaluation.md)
- [ADR 0006: judge calibration](docs/adr/0006-judge-calibration.md)
- [ADR 0007: the LLM judge](docs/adr/0007-llm-judge.md)

## Licence

[MIT](LICENSE)
