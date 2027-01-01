from collections.abc import Iterator

import pytest
from reset_db import reset

from support_agent_evals import gateway, gemini
from support_agent_evals.store import Connection, connect


@pytest.fixture(autouse=True)
def no_live_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test that tries to reach Ollama or Gemini fails, also on a computer where it could."""
    monkeypatch.setattr(gateway, "OLLAMA_URL", "http://live-model-calls.invalid")
    monkeypatch.setattr(gemini, "GEMINI_URL", "http://live-model-calls.invalid")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


@pytest.fixture(scope="session")
def shared_conn() -> Iterator[Connection]:
    # An unreachable database is an error, not a skip: a skipped test looks like a passing run.
    with connect() as conn:
        yield conn


@pytest.fixture
def conn(shared_conn: Connection) -> Connection:
    """A connection to a freshly seeded database."""
    reset(shared_conn)
    return shared_conn
