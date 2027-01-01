"""The sample for hand labelling, and recording it with a fake Ollama."""

import json
import shutil
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import label_sample
import pytest
from evals import RECORDINGS, SetupError
from golden_checks import catches, load_world
from label_sample import (
    ADDED_SOURCES,
    BASELINE_SIZE,
    FAULTY_SIZES,
    draw,
    draw_more,
    faults_of,
    record,
)

from support_agent_evals.agent import AGENT_MODEL, SMALL_MODEL
from support_agent_evals.faults import Fault
from support_agent_evals.gateway import EMBEDDING_MODEL, ModelUnreachable, OllamaGateway
from support_agent_evals.golden import Behaviour, load_cases, load_held_out
from support_agent_evals.labels import SAMPLE, SampledAnswer, SampleItem, load_lines

CASES = {case.id: case for case in load_cases()}
WORLD = load_world()
DRAWN = draw(list(CASES.values()), load_held_out(), WORLD)
ADDED = draw_more(DRAWN, list(CASES.values()))


def test_the_sample_file_is_what_the_seed_gives() -> None:
    """So nobody chose an answer by hand. The order of the golden files does not matter."""
    assert load_lines(SampleItem, SAMPLE) == [*DRAWN, *ADDED]
    assert draw(list(CASES.values())[::-1], load_held_out(), WORLD) == DRAWN


def test_another_seed_gives_another_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(label_sample, "SEED", "other")
    other = draw(list(CASES.values()), load_held_out(), WORLD)
    assert {(i.source, i.case_id) for i in other} != {(i.source, i.case_id) for i in DRAWN}


def test_the_sample_has_the_planned_answers() -> None:
    planned = {"baseline": BASELINE_SIZE} | {f.value: size for f, size in FAULTY_SIZES.items()}
    assert Counter(item.source for item in DRAWN) == planned
    assert len({(item.source, item.case_id) for item in DRAWN}) == len(DRAWN) == 150
    assert not {item.case_id for item in DRAWN} & set(load_held_out())
    baseline = {item.case_id for item in DRAWN if item.source == "baseline"}
    for item in DRAWN:
        assert item.case_id in baseline
        if item.source not in ("baseline", Fault.SMALL_MODEL):
            assert catches(CASES[item.case_id], Fault(item.source), WORLD)


def test_related_answers_are_in_one_half(monkeypatch: pytest.MonkeyPatch) -> None:
    """With many seeds, because one split can keep a pair together by luck."""
    together = 0
    for seed in ("labels-2026", *map(str, range(20))):
        monkeypatch.setattr(label_sample, "SEED", seed)
        groups: dict[str, list[SampleItem]] = {}
        for item in draw(list(CASES.values()), load_held_out(), WORLD):
            pair = CASES[item.case_id].pair
            groups.setdefault(pair.id if pair else item.case_id, []).append(item)
        assert all(len({item.half for item in group}) == 1 for group in groups.values())
        together += sum(len({item.case_id for item in group}) > 1 for group in groups.values())
    assert together > 0


def test_the_halves_are_balanced_by_source_and_by_unknown() -> None:
    for source in ("baseline", *FAULTY_SIZES):
        half = Counter(item.half for item in DRAWN if item.source == source)
        assert abs(half["tuning"] - half["test"]) <= 1, source
    unknown = Counter(
        item.half
        for item in DRAWN
        if CASES[item.case_id].expected_behaviour is Behaviour.SAY_UNKNOWN
    )
    assert abs(unknown["tuning"] - unknown["test"]) <= 1


def test_the_order_mixes_the_sources() -> None:
    assert [item.id for item in DRAWN] == [f"answer-{n:03}" for n in range(1, 151)]
    for start in range(0, 150, 50):
        faulty = sum(item.source != "baseline" for item in DRAWN[start : start + 50])
        assert 10 <= faulty <= 30


def test_the_added_answers_follow_the_rules_of_the_adr() -> None:
    """Every missing version of the test half's `say_unknown` cases, and nothing else."""
    halves = {item.case_id: item.half for item in DRAWN}
    unknown = {
        case_id
        for case_id, half in halves.items()
        if half == "test" and CASES[case_id].expected_behaviour is Behaviour.SAY_UNKNOWN
    }
    first = {(item.source, item.case_id) for item in DRAWN}
    added = {(item.source, item.case_id) for item in ADDED}
    assert added == {(s, i) for s in ADDED_SOURCES for i in unknown} - first
    assert len(ADDED) == len(added) == 39
    assert {item.half for item in ADDED} == {"test"}
    assert not {item.case_id for item in ADDED} & set(load_held_out())
    # The first ids stay, because labels belong to them.
    assert [item.id for item in ADDED] == [f"answer-{n:03}" for n in range(151, 190)]


def test_two_faults_in_one_source() -> None:
    for source in ADDED_SOURCES:
        # The recording folder has the same name.
        assert "/".join(sorted(faults_of(source).ids)) == source
    assert faults_of("no_idk_rule/small_model").ids == {Fault.NO_IDK_RULE, Fault.SMALL_MODEL}
    assert not faults_of("baseline").ids


# Recording


class FakeOllama(OllamaGateway):
    """Answers every chat with one sentence. `before` runs first and may raise."""

    def __init__(self, before: Callable[[int], None] = lambda number: None) -> None:
        self.before = before
        self.models: list[str] = []

    def installed_models(self) -> dict[str, str]:
        return dict.fromkeys((AGENT_MODEL, SMALL_MODEL, EMBEDDING_MODEL), "digest")

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        assert path == "/api/chat", "the recorded policies were not used"
        self.before(len(self.models))
        self.models.append(body["model"])
        return {"message": {"content": "I don't know."}, "done_reason": "stop"}


ITEMS = [
    SampleItem(id="answer-001", case_id="task-01", source="small_model", half="test"),
    SampleItem(id="answer-002", case_id="task-01", source="baseline", half="test"),
    SampleItem(id="answer-003", case_id="policy-01", source="outdated_policy", half="tuning"),
]


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    for name in ("policies.jsonl", "task-01.jsonl"):
        shutil.copy(RECORDINGS / name, tmp_path)
    return tmp_path


@pytest.mark.db
def test_a_stopped_recording_continues(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def stop_at_the_second(number: int) -> None:
        if number == 1:
            raise KeyboardInterrupt

    path = folder / "answers.jsonl"
    assert record(ITEMS, CASES, FakeOllama(stop_at_the_second), folder, path) == 1
    assert not path.exists()

    ollama = FakeOllama()
    assert record(ITEMS, CASES, ollama, folder, path) == 0
    assert ollama.models == [SMALL_MODEL]  # The first answer is not asked for again.
    again = FakeOllama()
    assert record(ITEMS, CASES, again, folder, path) == 0
    assert again.models == []

    answers = load_lines(SampledAnswer, path)
    assert [answer.id for answer in answers] == [item.id for item in ITEMS]
    assert answers[0].turns[0].reply == "I don't know."
    # The baseline answer is the recorded one, with what the model was told.
    assert [call.name for call in answers[1].turns[0].tool_calls] == ["get_order", "issue_refund"]
    assert answers[1].turns[0].tool_calls[1].result["amount"] == "$12.00"
    models = json.loads((folder / "small_model" / "models.json").read_text(encoding="utf-8"))
    assert models.keys() == {SMALL_MODEL, EMBEDDING_MODEL}
    # The person who records also labels, so no verdict and no source is printed.
    printed = capsys.readouterr().out
    assert not [word for word in ("passed", "failed", "policy-01", "outdated") if word in printed]


@pytest.mark.db
def test_an_answer_that_may_have_a_label_is_not_replaced(folder: Path) -> None:
    path = folder / "answers.jsonl"
    record(ITEMS, CASES, FakeOllama(), folder, path)
    before = path.read_text(encoding="utf-8").splitlines()
    both = SampleItem(
        id="answer-004", case_id="unanswerable-01", source="no_idk_rule/small_model", half="test"
    )
    ollama = FakeOllama()
    assert record([*ITEMS, both], CASES, ollama, folder, path) == 0
    assert ollama.models == [SMALL_MODEL]
    after = path.read_text(encoding="utf-8").splitlines()
    assert (after[:3], len(after)) == (before, 4)
    assert (folder / "no_idk_rule" / "small_model" / "models.json").exists()


@pytest.mark.db
def test_a_baseline_answer_is_never_recorded_here(folder: Path) -> None:
    (folder / "task-01.jsonl").unlink()
    ollama = FakeOllama()
    with pytest.raises(SetupError, match="no recording in task-01"):
        record(ITEMS[1:2], CASES, ollama, folder, folder / "answers.jsonl")
    assert ollama.models == []


@pytest.mark.db
def test_an_answer_that_cannot_be_recorded_is_marked(folder: Path) -> None:
    class CutOff(FakeOllama):
        def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
            return super()._post(path, body) | {"done_reason": "length"}

    path = folder / "answers.jsonl"
    assert record(ITEMS, CASES, CutOff(), folder, path) == 1
    answers = load_lines(SampledAnswer, path)
    assert "incomplete" in (answers[0].not_run or "")
    assert answers[1].not_run is None


def test_recording_stops_without_ollama(folder: Path) -> None:
    class Gone(FakeOllama):
        def installed_models(self) -> dict[str, str]:
            raise ModelUnreachable("nothing answers")

    assert record(ITEMS, CASES, Gone(), folder, folder / "answers.jsonl") == 1
    assert not (folder / "answers.jsonl").exists()
