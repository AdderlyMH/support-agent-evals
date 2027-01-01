"""Checks on the seed file and the database image. No database."""

import re
from pathlib import Path

from reset_db import load_seed

from support_agent_evals.agent import AGENT_MODEL
from support_agent_evals.gateway import EMBEDDING_MODEL

ROOT = Path(__file__).parents[1]


def image_tags(text: str) -> list[str]:
    return re.findall(r"^\s*image: pgvector/pgvector:(\S+)$", text, flags=re.MULTILINE)


def test_compose_and_the_workflows_use_the_same_exact_image_tag() -> None:
    compose = image_tags((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert len(compose) == 1
    for name in ("ci", "nightly"):
        workflow = (ROOT / f".github/workflows/{name}.yml").read_text(encoding="utf-8")
        assert image_tags(workflow) == compose
    assert re.fullmatch(r"\d+\.\d+\.\d+-pg\d+-\w+", compose[0])


def test_only_the_nightly_workflow_calls_a_live_model() -> None:
    """A pull request must not wait for a model, and must not depend on one."""
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    nightly = (ROOT / ".github/workflows/nightly.yml").read_text(encoding="utf-8")
    assert "evals.py check" in ci
    assert "retrieval.py check" in ci
    assert "retrieval.py record" not in ci
    assert "judge.py check" in ci
    assert ci.count("judge.py") == 1
    assert "GEMINI" not in ci
    assert "ollama" not in ci.lower()
    assert "evals.py record --nightly" in nightly
    assert "pull_request" not in nightly
    assert AGENT_MODEL in nightly and EMBEDDING_MODEL in nightly


def test_every_workflow_switches_the_telemetry_off() -> None:
    switches = '\nenv:\n  RAGAS_DO_NOT_TRACK: "true"\n  DEEPEVAL_TELEMETRY_OPT_OUT: "1"\n'
    for path in (ROOT / ".github/workflows").glob("*.yml"):
        assert switches in path.read_text(encoding="utf-8")


def test_the_database_is_open_to_this_computer_only() -> None:
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    ports = re.findall(r'^\s*- "(.*:5432)"$', compose, flags=re.MULTILINE)
    assert ports == ["127.0.0.1:5434:5432"]


def test_seed_is_synthetic_and_consistent() -> None:
    seed = load_seed()
    assert len(seed.customers) == 10
    assert len(seed.orders) == 30
    assert all(customer.email.endswith("@example.com") for customer in seed.customers)
    for entry in seed.orders:
        # These come from the refunds list, so a value here would be silently ignored.
        assert entry.order.refunded_cents == 0
        assert all(item.refunded_quantity == 0 for item in entry.order.items)
