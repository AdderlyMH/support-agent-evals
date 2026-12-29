# Rules for working in this repo

1. Never commit or push. The owner runs those git commands.
2. No real personal data and no secrets in the repo.
3. Pull request checks make no live model calls.
4. Never lower a threshold or edit an expected answer to make a run pass. Report the failure instead.
5. A new check needs proof that it can fail.
6. Reports state sample size and uncertainty.
7. While fixing, re-run only the failing tests. Run everything once at the end.

## Commands

```shell
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

The benchmark (`scripts/bench_models.py`) calls live models and is slow. Run it only when asked.
