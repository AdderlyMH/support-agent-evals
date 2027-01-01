"""How well a scorer agrees with the labels of a person, against the bar in ADR 0006.

Pure functions. No model and no files. It is not a script.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from eval_report import rate

from support_agent_evals.labels import Verdict

# From docs/adr/0006-judge-calibration.md, written before any label. Never lower them.
MIN_CAUGHT = 0.85
MIN_PASSED = 0.85
MIN_KAPPA = 0.7
MIN_ANSWERS = 10  # Bad ones, and good ones too.
MAX_UNSURE = 0.2

Pair = tuple[Verdict, Verdict]  # The person first, then the scorer.


@dataclass(frozen=True)
class Calibration:
    caught: list[bool]  # One per bad answer: did the scorer say no?
    passed: list[bool]  # One per good answer: did the scorer say yes?
    kappa: float | None
    person_unsure: int
    scorer_unsure: int

    @property
    def not_measured(self) -> str | None:
        """Why the answers cannot decide, or None."""
        total = len(self.caught) + len(self.passed) + self.person_unsure
        if self.person_unsure > MAX_UNSURE * total:
            return f"the person was unsure about {self.person_unsure} of {total}"
        for name, answers in (("bad", self.caught), ("good", self.passed)):
            if len(answers) < MIN_ANSWERS:
                return f"only {len(answers)} {name} answers, {MIN_ANSWERS} are needed"
        return None

    @property
    def meets_the_bar(self) -> bool:
        return (
            self.not_measured is None
            and sum(self.caught) >= MIN_CAUGHT * len(self.caught)
            and sum(self.passed) >= MIN_PASSED * len(self.passed)
            and self.kappa is not None
            and self.kappa >= MIN_KAPPA
        )

    @property
    def verdict(self) -> str:
        if self.not_measured:
            return f"not measured: {self.not_measured}"
        return "meets the bar" if self.meets_the_bar else "misses the bar"

    def row(self, name: str, *, verdict: bool = True) -> str:
        kappa = "none" if self.kappa is None else f"{self.kappa:.2f}"
        cells = [
            name,
            rate(self.caught),
            rate(self.passed),
            kappa,
            f"{self.person_unsure} / {self.scorer_unsure}",
        ]
        return f"| {' | '.join([*cells, self.verdict] if verdict else cells)} |"


HEADER = "| {} | Bad caught | Good passed | Kappa | Unsure: person / scorer |"


def header(name: str, *, verdict: bool = True) -> list[str]:
    columns = 6 if verdict else 5
    return [HEADER.format(name) + (" Result |" if verdict else ""), "|" + "---|" * columns]


def calibrate(pairs: Sequence[Pair]) -> Calibration:
    """Answers the person is unsure about are left out. An unsure scorer counts as wrong."""
    judged = [(person, scorer) for person, scorer in pairs if person is not Verdict.UNSURE]
    return Calibration(
        caught=[scorer is Verdict.NO for person, scorer in judged if person is Verdict.NO],
        passed=[scorer is Verdict.YES for person, scorer in judged if person is Verdict.YES],
        kappa=kappa(judged),
        person_unsure=len(pairs) - len(judged),
        scorer_unsure=sum(scorer is Verdict.UNSURE for _, scorer in judged),
    )


def kappa(pairs: Sequence[Pair]) -> float | None:
    """Cohen's kappa. None if both always give the same single verdict, or without answers."""
    if not pairs:
        return None
    total = len(pairs)
    agreed = sum(a is b for a, b in pairs) / total
    first, second = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    by_chance = sum(first[v] * second[v] for v in Verdict) / total**2
    return None if by_chance == 1 else (agreed - by_chance) / (1 - by_chance)


def best_threshold(scores: Sequence[tuple[Verdict, float]]) -> float:
    """The score from which an answer passes: the highest kappa, and the strictest if equal.

    Use it on the tuning half only.
    """
    candidates = sorted({score for _, score in scores}, reverse=True)

    def value(threshold: float) -> float:
        found = calibrate([(person, at(threshold, score)) for person, score in scores]).kappa
        return -1.0 if found is None else found

    return max(candidates, key=value)  # max keeps the first of equal ones.


def at(threshold: float, score: float) -> Verdict:
    return Verdict.YES if score >= threshold else Verdict.NO
