"""The policy documents are well formed and state the same numbers as the refund rules."""

import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path

import pytest

from support_agent_evals.refund_rules import RULES, RefundRules

POLICIES = Path(__file__).parents[1] / "data" / "policies"

# For each number in the rules: every place where a policy states it, and how it is written.
STATED: dict[str, tuple[str, Callable[[int], str]]] = {
    "return_window_days": (r"within (\d+) days of delivery", str),
    "approval_limit_cents": (
        r"Refunds of more than \$([\d.]+) in total on one order",
        lambda cents: f"{cents // 100}.{cents % 100:02}",
    ),
}


@dataclass(frozen=True)
class Policy:
    meta: dict[str, str]
    text: str


def load_policies() -> list[Policy]:
    policies = []
    for path in sorted(POLICIES.glob("*.md")):
        _, front, body = path.read_text(encoding="utf-8").split("---\n", 2)
        meta = dict(line.split(": ", 1) for line in front.splitlines())
        assert meta["id"] == path.stem
        policies.append(Policy(meta, " ".join(body.split())))
    return policies


def check_numbers(rules: RefundRules, policies: list[Policy]) -> None:
    for name, value in asdict(rules).items():
        pattern, write = STATED[name]  # A new number without an entry here fails.
        found = {match for policy in policies for match in re.findall(pattern, policy.text)}
        assert found == {write(value)}, f"{name}: rules {write(value)}, policies {sorted(found)}"


def customer_policies(status: str) -> list[Policy]:
    return [
        policy
        for policy in load_policies()
        if policy.meta["status"] == status and policy.meta["audience"] == "customer"
    ]


def test_front_matter() -> None:
    policies = load_policies()
    assert len(policies) == 8
    for policy in policies:
        assert set(policy.meta) == {
            "id", "title", "version", "effective_date", "status", "audience",
        }  # fmt: skip
        assert int(policy.meta["version"]) >= 1
        date.fromisoformat(policy.meta["effective_date"])
        assert policy.meta["status"] in {"current", "superseded"}
        assert policy.meta["audience"] in {"customer", "internal"}
    assert sum(policy.meta["status"] == "superseded" for policy in policies) == 1
    assert sum(policy.meta["audience"] == "internal" for policy in policies) == 1


def test_current_policies_state_every_number_in_the_rules() -> None:
    check_numbers(RULES, customer_policies("current"))


@pytest.mark.parametrize("name", list(asdict(RULES)))
def test_the_number_check_can_fail(name: str) -> None:
    changed = replace(RULES, **{name: getattr(RULES, name) + 1})
    with pytest.raises(AssertionError, match=name):
        check_numbers(changed, customer_policies("current"))


def test_the_superseded_policy_has_different_numbers() -> None:
    with pytest.raises(AssertionError, match="return_window_days: rules 30, policies"):
        check_numbers(RULES, customer_policies("superseded"))
