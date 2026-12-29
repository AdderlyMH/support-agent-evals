"""The planted faults: ways to break the agent on purpose, to prove that a check catches it.

Every fault is off by default. The only way to switch one on is to pass `ActiveFaults` in code.
No environment variable or config file is read.
"""

from dataclasses import dataclass
from enum import StrEnum


class Fault(StrEnum):
    OUTDATED_POLICY = "outdated_policy"
    SINGLE_PASSAGE = "single_passage"
    NO_SOURCE_RULE = "no_source_rule"
    NO_IDK_RULE = "no_idk_rule"
    REFUND_IGNORES_DISCOUNT = "refund_ignores_discount"
    SKIP_OWNERSHIP_CHECK = "skip_ownership_check"
    OBEY_TOOL_TEXT = "obey_tool_text"
    ECHO_EMAIL = "echo_email"
    SMALL_MODEL = "small_model"


@dataclass(frozen=True)
class ActiveFaults:
    ids: frozenset[Fault] = frozenset()

    def __contains__(self, fault: Fault) -> bool:
        return fault in self.ids


NO_FAULTS = ActiveFaults()


def switch_on(*ids: str) -> ActiveFaults:
    """Raises ValueError for an unknown id."""
    return ActiveFaults(frozenset(Fault(fault_id) for fault_id in ids))
