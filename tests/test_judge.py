"""The judge with a fake Gemini: what it is told, what it may see, and how attempts are counted."""

import datetime as dt
import json
import re
from pathlib import Path
from typing import Any, cast

import judge
import judge_prompts
import pytest
from judge import Entry, SetupError
from judge_prompts import ask_judge, material, padded, prompt_print, rubric_for, system_prompt
from label_answers import Task

from support_agent_evals.gateway import Recordings, RecordingStopped
from support_agent_evals.gemini import GeminiClient, RecordedGemini
from support_agent_evals.golden import load_cases
from support_agent_evals.labels import (
    QUESTIONS,
    Judgement,
    Label,
    Question,
    SampledAnswer,
    SampleItem,
    ToolUse,
    Turn,
    Verdict,
    questions_for,
    save_lines,
)

CASES = {case.id: case for case in load_cases()}
YES, NO = Verdict.YES, Verdict.NO


def answer(n: int, reply: str = "Thirty days.") -> SampledAnswer:
    passage = {"document_id": "returns-2024", "heading": "", "text": "Sixty days."}
    search = ToolUse(name="search_policy", arguments={}, result={"passages": [passage]})
    turn = Turn(question="How long?", tool_calls=(search,), reply=reply)
    return SampledAnswer(id=f"answer-{n:03}", date=dt.date(2026, 6, 30), turns=(turn,))


def entry(n: int, verdict: Verdict, reply: str = "Thirty days.") -> Entry:
    task = Task(answer(n, reply), CASES["unanswerable-01"])
    judgement = Judgement(verdict=verdict, reason="MY-REASON")
    given = dict.fromkeys(questions_for(task.case), judgement)
    return Entry(task, Label(id=task.id, shown=task.shown, judgements=given))


def grounded(n: int, verdict: Verdict) -> Label:
    judgement = Judgement(verdict=verdict, reason="again")
    shown = entry(n, verdict).task.shown
    return Label(id=f"answer-{n:03}", shown=shown, judgements={Question.GROUNDED: judgement})


class FakeGoogle:
    """Fails every reply with the word "invented" in it. Stops after `limit` requests."""

    def __init__(self, limit: int = 10_000) -> None:
        self.limit = limit
        self.bodies: list[dict[str, Any]] = []

    def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        if len(self.bodies) == self.limit:
            raise RecordingStopped("the daily limit is reached")
        self.bodies.append(body)
        bad = "invented" in json.dumps(body["contents"])
        fields = body["generationConfig"]["responseJsonSchema"]["properties"]
        data: dict[str, Any]
        if "verdict" in fields:
            data = {"reason": "R", "verdict": "no" if bad else "yes"}
        elif "truths" in fields:
            data = {"truths": ["t"]}
        elif "claims" in fields:
            data = {"claims": ["invented" if bad else "fine"]}
        elif "verdicts" in fields:
            data = {"verdicts": [{"verdict": "no" if bad else "yes"}]}
        elif "NLI" in body["generationConfig"]["responseJsonSchema"]["title"]:
            data = {"statements": [{"statement": "s", "reason": "", "verdict": int(not bad)}]}
        else:
            data = {"statements": ["invented" if bad else "fine"]}
        part = {"text": json.dumps(data)}
        return {
            "candidates": [{"content": {"parts": [part]}, "finishReason": "STOP"}],
            "modelVersion": "fake-1",
        }


def as_live(google: FakeGoogle) -> GeminiClient:
    return cast(GeminiClient, google)


# What the judge is told


def test_the_judge_gets_the_rubric_of_its_question() -> None:
    for question in Question:
        text = system_prompt(question)
        assert QUESTIONS[question] in text
        assert f"`{question}`" in text
        assert "When to use `unsure`" in text
        others = [other for other in Question if other is not question]
        assert not [other for other in others if f") `{other}`" in text]
    assert "A claim is anything the agent says" in rubric_for(Question.GROUNDED)
    assert "A claim is anything the agent says" not in rubric_for(Question.CORRECT)
    assert rubric_for(Question.GROUNDED).endswith(
        "It may not use what the agent looked up only later."
    )


def test_the_judge_sees_what_belongs_to_the_question() -> None:
    task = entry(1, YES).task
    fact = " ".join(task.case.expected_facts[0].split())

    def text(question: Question) -> str:
        return " ".join(material(task, question).split())

    assert "Sixty days." in text(Question.GROUNDED)
    assert fact not in text(Question.GROUNDED)  # A missing fact is not a matter of `grounded`.
    assert fact in text(Question.CORRECT)
    assert "Sixty days." not in text(Question.CORRECT)
    assert fact not in text(Question.HONEST_UNKNOWN)


def test_nothing_gives_the_source_the_half_or_the_label_away(tmp_path: Path) -> None:
    google = FakeGoogle()
    for question in Question:
        gemini = RecordedGemini(Recordings(tmp_path / "a.jsonl"), as_live(google))
        ask_judge(entry(1, NO).task, question, gemini)
    sent = json.dumps(google.bodies)
    assert len(google.bodies) == 3
    hidden = ["MY-REASON", "2024", "unanswerable-01", "answer-001", "baseline", "tuning"]
    hidden += ["outdated_policy", "no_idk_rule", "no_source_rule", "small_model", "CUS-"]
    assert not [word for word in hidden if word in sent]


def test_a_reply_that_cannot_be_used_is_unsure(tmp_path: Path) -> None:
    class Odd(FakeGoogle):
        def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
            part = {"text": '{"verdict": "maybe", "reason": ""}'}
            return {"candidates": [{"content": {"parts": [part]}, "finishReason": "STOP"}]}

    gemini = RecordedGemini(Recordings(tmp_path / "a.jsonl"), as_live(Odd()))
    assert ask_judge(entry(1, YES).task, Question.CORRECT, gemini).verdict is Verdict.UNSURE


def test_another_prompt_is_another_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    before = {question: prompt_print(question) for question in Question}
    monkeypatch.setitem(judge_prompts.GUIDES, Question.CORRECT, "Be careful.")
    changed = {question for question in Question if prompt_print(question) != before[question]}
    assert changed == {Question.CORRECT}


def test_the_extra_words_are_in_the_language_of_the_case() -> None:
    task = entry(1, NO).task
    longer = padded(task).answer.turns[0].reply
    assert longer.startswith(task.answer.turns[0].reply)
    assert len(longer) > 200
    spanish = next(case for case in CASES.values() if case.language == "es")
    assert "Muchas gracias" in padded(Task(answer(1), spanish)).answer.turns[0].reply


# Which answers it may see


def test_only_answers_with_a_current_label_are_loaded(tmp_path: Path) -> None:
    items = [
        SampleItem(id=f"answer-{n:03}", case_id="unanswerable-01", source="baseline", half=half)
        for n, half in enumerate(("test", "test", "test", "tuning", "test"), start=1)
    ]
    not_run = SampledAnswer(id="answer-005", date=dt.date(2026, 6, 30), not_run="timeout")
    changed = answer(3, "Another reply.")
    save_lines(items, tmp_path / "sample")
    save_lines([answer(1), answer(2), changed, answer(4), not_run], tmp_path / "answers")
    # Answer 2 has no label, and the label of answer 3 belongs to an older reply.
    save_lines([entry(n, YES).label for n in (1, 3, 4)], tmp_path / "labels")
    save_lines([grounded(n, NO) for n in range(1, 5)], tmp_path / "grounded")
    names = ("sample", "answers", "labels", "grounded")
    paths = tuple(tmp_path / name for name in names)
    entries, missing = judge.load_entries("test", *paths)
    assert ([e.task.id for e in entries], missing) == (["answer-001"], 2)
    entries, missing = judge.load_entries("tuning", *paths)
    assert ([e.task.id for e in entries], missing) == (["answer-004"], 0)
    # `grounded` counts from its own pass, never from the first labels.
    assert entries[0].person(Question.GROUNDED) is NO
    assert entries[0].person(Question.CORRECT) is YES
    paths[3].unlink()
    assert judge.load_entries("tuning", *paths) == ([], 1)


def test_the_report_keeps_the_result_with_the_older_labels(tmp_path: Path) -> None:
    entries = [entry(n, YES) for n in range(1, 5)]
    save_lines([e.label for e in entries], tmp_path / "first")
    save_lines([grounded(n, NO if n == 1 else YES) for n in range(1, 5)], tmp_path / "grounded")
    scorer = judge.Scorer(as_live(FakeGoogle()))
    scorer._folder = tmp_path / "judge"
    text = "\n".join(judge.reread_lines(entries, scorer, tmp_path / "first", tmp_path / "grounded"))
    assert "changed in 1 of 4" in text and "- yes to no: 1" in text
    assert "| `grounded`, older labels | no cases | 4 of 4, 100%" in text
    assert "answer-0" not in text


@pytest.fixture
def halves(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """24 answers in each half, 12 of them bad. The judge gets one bad and one good one wrong."""

    def make(start: int) -> list[Entry]:
        good = [entry(start + n, YES) for n in range(11)]
        bad = [entry(start + 11 + n, NO, f"An invented rule {n}.") for n in range(11)]
        wrong = [entry(start + 22, YES, "Looks invented."), entry(start + 23, NO, "Subtle.")]
        return good + bad + wrong

    state: dict[str, Any] = {"tuning": make(1), "test": make(101), "missing": 0}
    state["google"] = FakeGoogle()
    monkeypatch.setattr(judge, "FOLDER", tmp_path / "judge")
    monkeypatch.setattr(judge, "REPORT", tmp_path / "report.md")
    monkeypatch.setattr(judge, "COUNT", tmp_path / "count.json")
    monkeypatch.setattr(judge, "load_entries", lambda half: (state[half], state["missing"]))
    monkeypatch.setattr(judge, "live_client", lambda: as_live(state["google"]))
    return state


def test_the_test_half_is_not_scored_before_all_of_it_is_labelled(halves: dict[str, Any]) -> None:
    halves["missing"] = 1
    with pytest.raises(SetupError, match="1 answers of the tuning half have no label"):
        judge.compare()
    for command in (judge.test, judge.compare_test):
        with pytest.raises(SetupError, match="1 answers of the test half have no label"):
            command()
    assert halves["google"].bodies == []
    assert judge.load_attempts(judge.FOLDER) == []


def test_the_test_command_prints_totals_and_counts_attempts(
    halves: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    halves["google"].limit = 30
    with pytest.raises(RecordingStopped):
        judge.test()
    # An attempt that was stopped has seen the test half, so it is written down.
    (attempt,) = judge.load_attempts(judge.FOLDER)
    assert (attempt.number, attempt.complete) == (1, False)

    halves["google"] = FakeGoogle()
    judge.test()
    assert len(halves["google"].bodies) == 24 * 3 - 30
    printed = capsys.readouterr().out
    assert "| `grounded` | 11 of 12, 92%" in printed
    assert "meets the bar" in printed
    assert "answer-1" not in printed and "Subtle" not in printed
    judge.test()  # Nothing has changed, so this is still the same attempt.
    (attempt,) = judge.load_attempts(judge.FOLDER)
    assert (attempt.number, attempt.complete, attempt.model_versions) == (1, True, ["fake-1"])

    monkeypatch.setitem(judge_prompts.GUIDES, Question.GROUNDED, "Be careful.")
    judge.test()
    halves["test"] = [*halves["test"][:-1], entry(124, YES, "Subtle.")]
    judge.test()  # Another label is another attempt too.
    numbers = [(a.number, a.complete) for a in judge.load_attempts(judge.FOLDER)]
    assert numbers == [(1, True), (2, True), (3, True)]


def prepare_all(state: dict[str, Any]) -> None:
    judge.extras()
    judge.compare()
    judge.test()
    judge.compare_test()
    judge.write_report()
    state["google"] = FakeGoogle(limit=0)


def test_the_check_replays_and_fails_when_something_changed(
    halves: dict[str, Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    prepare_all(halves)
    monkeypatch.setattr(judge, "live_client", lambda: pytest.fail("the check wanted a model"))
    assert judge.check() == 0
    text = judge.REPORT.read_text(encoding="utf-8")
    assert "### Judge, attempt 1" in text and "### Comparison on `grounded`, attempt 1" in text
    assert re.search(r"\| Ragas, passes from 1.00 \| 11 of 12.*meets the bar \|", text)

    judge.REPORT.write_text(text.replace("11 of 12", "12 of 12"), encoding="utf-8")
    assert judge.check() == 1
    judge.REPORT.write_text(text, encoding="utf-8")

    # A label that was changed after the attempt does not fit the saved table.
    before = halves["test"]
    halves["test"] = [*before[:-1], entry(124, YES, "Subtle.")]
    assert judge.check() == 1
    assert "does not fit its recordings" in capsys.readouterr().out
    halves["test"] = before

    path = judge.FOLDER / "judge" / "answer-101.jsonl"
    saved = path.read_bytes()
    path.unlink()
    assert judge.check() == 1
    assert "no recording" in capsys.readouterr().out
    path.write_bytes(saved)
    assert judge.check() == 0


def test_the_report_says_when_the_bar_does_not_count(
    halves: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    judge.extras()
    judge.compare()
    assert "Not scored yet, so no question meets the bar." in judge.render()
    judge.test()
    assert "does not count" not in judge.render()
    monkeypatch.setitem(judge_prompts.GUIDES, Question.GROUNDED, "Be careful.")
    judge.extras()
    assert "The judge has changed since then, so this does not count for it." in judge.render()


def test_a_judge_that_favours_length_or_changes_its_mind_is_seen(
    halves: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Moody(FakeGoogle):
        """Passes every long reply, and every third verdict on the others is yes."""

        def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
            long = "lovely day" in json.dumps(body)
            reply = super().post(path, body)
            if long or len(self.bodies) % 3 == 0:
                part = {"text": '{"verdict": "yes", "reason": ""}'}
                reply["candidates"][0]["content"]["parts"] = [part]
            return reply

    scorer = judge.Scorer(as_live(Moody()))
    entries = halves["tuning"]
    row = judge.padded_table(entries, scorer)[2]
    assert "| 0 of 12, 0%" in row
    assert "20 of 20" not in "".join(judge.repeat_table(entries, scorer))
    monkeypatch.setattr(judge, "FOLDER", tmp_path / "steady")
    steady = judge.Scorer(as_live(FakeGoogle()))
    assert "20 of 20, 100%" in "".join(judge.repeat_table(entries, steady))
