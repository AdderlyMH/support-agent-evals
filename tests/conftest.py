from collections.abc import Iterator

import pytest
from reset_db import reset

from support_agent_evals.store import Connection, connect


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
