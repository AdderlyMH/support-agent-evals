"""Checks on the seed file and the database image. No database."""

import re
from pathlib import Path

from reset_db import load_seed

ROOT = Path(__file__).parents[1]


def image_tags(text: str) -> list[str]:
    return re.findall(r"^\s*image: pgvector/pgvector:(\S+)$", text, flags=re.MULTILINE)


def test_compose_and_ci_use_the_same_exact_image_tag() -> None:
    compose = image_tags((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    ci = image_tags((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    assert len(compose) == 1
    assert compose == ci
    assert re.fullmatch(r"\d+\.\d+\.\d+-pg\d+-\w+", compose[0])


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
