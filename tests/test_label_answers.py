"""The labelling tool, with scripted input. No model and no database."""

import datetime as dt
from collections.abc import Iterator, Sequence
from pathlib import Path

import label_answers
import pytest
from label_answers import (
    Task,
    choose_again,
    describe,
    label,
    label_grounded,
    label_others,
    load_tasks,
    look_again,
)

from support_agent_evals.golden import load_cases
from support_agent_evals.labels import (
    QUESTIONS,
    Label,
    Question,
    SampledAnswer,
    SampleItem,
    ToolUse,
    Turn,
    Verdict,
    final_labels,
    load_lines,
    questions_for,
    save_lines,
)

CASES = {case.id: case for case in load_cases()}
ROOT = Path(__file__).parents[1]


def passage(document_id: str, text: str, heading: str = "") -> dict[str, object]:
    title = "Returns (2024)" if document_id == "returns-2024" else "Returns"
    return {
        "document_id": document_id,
        "version": 1,
        "title": title,
        "heading": heading,
        "text": text,
    }


def search(*passages: dict[str, object]) -> ToolUse:
    result = {"passages": list(passages)}
    return ToolUse(name="search_policy", arguments={"query": "return days"}, result=result)


def answer(n: int, reply: str = "It is 30 days.", *tools: ToolUse) -> SampledAnswer:
    turn = Turn(question="How long do I have?", tool_calls=tools, reply=reply)
    return SampledAnswer(id=f"answer-{n:03}", date=dt.date(2026, 6, 30), turns=(turn,))


def tasks(count: int, case_id: str = "policy-01") -> list[Task]:
    return [Task(answer(n), CASES[case_id]) for n in range(1, count + 1)]


def type_in(monkeypatch: pytest.MonkeyPatch, answers: Sequence[str]) -> list[str]:
    """Answer the prompts in order. When the answers run out, the input ends."""
    script: Iterator[str] = iter(answers)
    prompts: list[str] = []

    def reply(prompt: str) -> str:
        prompts.append(prompt)
        try:
            return next(script)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", reply)
    return prompts


def verdicts(path: Path) -> dict[str, list[str]]:
    return {
        item.id: [judgement.verdict.value for judgement in item.judgements.values()]
        for item in load_lines(Label, path)
    }


YES = ["y", ""]


def test_each_label_is_saved_and_the_tool_continues(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "labels.jsonl"
    # The input ends in the middle of the second answer, as when the window is closed.
    type_in(monkeypatch, [*YES, "n", "Señal: no dice 30", "y"])
    assert label(tasks(3), path) == 1
    assert verdicts(path) == {"answer-001": ["yes", "no"]}
    assert load_lines(Label, path)[0].judgements[Question.CORRECT].reason == "Señal: no dice 30"
    capsys.readouterr()
    type_in(monkeypatch, [*YES, *YES, "q"])
    assert label(tasks(3), path) == 2
    printed = capsys.readouterr().out
    assert "ANSWER 2 of 3   answer-002   labelled so far: 1" in printed
    assert "ANSWER 1 of 3" not in printed


def test_no_and_unsure_need_a_reason(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    type_in(monkeypatch, ["what?", "n", " ", "u", "", "u", "cannot tell", *YES])
    label(tasks(1), path)
    assert verdicts(path) == {"answer-001": ["unsure", "yes"]}


def test_go_back_to_a_question_and_to_an_answer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "labels.jsonl"
    # Back from the second question changes the first one.
    type_in(monkeypatch, [*YES, "b", "n", "invented", *YES])
    label(tasks(1), path)
    assert verdicts(path) == {"answer-001": ["no", "yes"]}
    # Back from the second answer: Enter keeps the first label, and the second one is changed.
    type_in(monkeypatch, ["b", "", "n", "fact is missing", *YES, *YES])
    assert label(tasks(2), path) == 2
    assert verdicts(path) == {"answer-001": ["no", "no"], "answer-002": ["yes", "yes"]}


def test_only_unknown_cases_get_the_third_question() -> None:
    assert questions_for(CASES["policy-01"]) == [Question.GROUNDED, Question.CORRECT]
    assert questions_for(CASES["unanswerable-01"]) == list(Question)


def test_a_label_of_another_answer_is_not_used(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "labels.jsonl"
    type_in(monkeypatch, [*YES, *YES])
    label(tasks(1), path)
    changed = [Task(answer(1, "It is 60 days."), CASES["policy-01"])]
    type_in(monkeypatch, [])
    assert label(changed, path) == 0
    assert "1 labels do not fit" in capsys.readouterr().out
    # The same when the expected facts change.
    case = CASES["policy-01"].model_copy(update={"expected_facts": ("Something else.",)})
    assert label([Task(answer(1), case)], path) == 0


def test_the_person_sees_everything_the_rubric_needs() -> None:
    order = ToolUse(
        name="get_order",
        arguments={"order_id": "ORD-1001"},
        result={"status": "delivered", "items": [{"sku": "MUG", "quantity": 2}]},
    )
    first = Turn(
        question="Can I return it?",
        tool_calls=(search(passage("returns", "Within 30 days.", "Window")), order),
        reply="Yes, within 30 days. [returns]",
    )
    second = Turn(
        question="Sure?",
        tool_calls=(search(passage("returns", "Within 30 days.", "Window")),),
        reply="Yes.",
    )
    case = next(case for case in CASES.values() if case.forbidden_statements)
    both = SampledAnswer(id="answer-001", date=dt.date(2026, 6, 30), turns=(first, second))
    text = describe(Task(both, case))
    for part in (
        "2026-06-30",
        "Can I return it?",
        "Sure?",
        "search_policy (query: return days)",
        "Within 30 days.",
        "get_order (order_id: ORD-1001)",
        "status: delivered",
        "sku: MUG, quantity: 2",
        "Yes, within 30 days. [document A]",
        "shown above",
    ):
        assert part in text
    plain = " ".join(text.split())
    for expected in (*case.expected_facts, *case.forbidden_statements):
        assert " ".join(expected.split()) in plain


def test_nothing_shows_where_an_answer_is_from(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The same conversation looks the same for every source and half."""
    reply = "You have 60 days [returns-2024]. See returns-2024."
    save_lines([answer(1, reply, search(passage("returns-2024", "60 days.")))], tmp_path / "a")
    screens = set()
    for source, half in (("baseline", "tuning"), ("outdated_policy", "test")):
        item = {"id": "answer-001", "case_id": "policy-01", "source": source, "half": half}
        save_lines([SampleItem.model_validate(item)], tmp_path / "sample")
        prompts = type_in(monkeypatch, [*YES, *YES])
        label(load_tasks(tmp_path / "sample", tmp_path / "a"), tmp_path / f"{source}.jsonl")
        screens.add(capsys.readouterr().out + "".join(prompts))
    assert len(screens) == 1
    screen = screens.pop()
    assert "You have 60 days [document A]. See document A." in screen
    for hidden in ("2024", "policy-01", "baseline", "outdated", "tuning", "fault", "cite", "check"):
        assert hidden not in screen


def test_an_answer_that_was_not_recorded_is_left_out(tmp_path: Path) -> None:
    sample = [
        SampleItem(id=f"answer-00{n}", case_id="policy-01", source="baseline", half="test")
        for n in (1, 2)
    ]
    save_lines(sample, tmp_path / "sample")
    with pytest.raises(SystemExit, match=r"label_sample\.py record"):
        load_tasks(tmp_path / "sample", tmp_path / "a")
    save_lines([answer(1)], tmp_path / "a")
    with pytest.raises(SystemExit, match="does not fit"):
        load_tasks(tmp_path / "sample", tmp_path / "a")
    missing = SampledAnswer(id="answer-002", date=dt.date(2026, 6, 30), not_run="timeout")
    save_lines([answer(1), missing], tmp_path / "a")
    assert [task.id for task in load_tasks(tmp_path / "sample", tmp_path / "a")] == ["answer-001"]


# `grounded` again


def test_grounded_is_asked_alone_and_blind(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Six answers, four with an older label. The two new ones are in the same pass."""
    first, again = tmp_path / "labels.jsonl", tmp_path / "grounded.jsonl"
    all_tasks = [Task(answer(n, f"Reply {n}."), CASES["unanswerable-01"]) for n in range(1, 7)]
    type_in(monkeypatch, ["n", "OLD-REASON", *YES, *YES] * 4)
    label(all_tasks[:4], first)
    before = first.read_bytes()
    capsys.readouterr()

    prompts = type_in(monkeypatch, [*YES, "n", "invented"])
    assert not label_grounded(all_tasks, first, again)
    stopped = capsys.readouterr().out
    assert "2 of 6 done" in stopped and "changed" not in stopped  # That would hint at old labels.
    prompts += type_in(monkeypatch, YES * 4)
    assert label_grounded(all_tasks, first, again)
    screen, end = capsys.readouterr().out.split("\n`grounded` changed")
    screen = " ".join((stopped + screen + "".join(prompts)).split())

    assert screen.count(QUESTIONS[Question.GROUNDED]) == 7  # Once more for the interrupted one.
    for question in (Question.CORRECT, Question.HONEST_UNKNOWN):
        assert QUESTIONS[question] not in screen
    fact = " ".join(all_tasks[0].case.expected_facts[0].split())
    for hidden in ("OLD-REASON", "Your label", "answer-0", "Expected", fact, "judge", "yes to"):
        assert hidden not in screen
    order = [int(part[0]) for part in screen.split("Reply ")[1:]]
    assert set(order) == set(range(1, 7)) and list(dict.fromkeys(order)) != sorted(set(order))
    assert len(verdicts(again)) == 6 and {len(v) for v in verdicts(again).values()} == {1}
    changed = sum(verdicts(again)[f"answer-{n:03}"] == ["yes"] for n in range(1, 5))
    assert f" in {changed} of 4 answers labelled before." in end
    assert f"- no to yes: {changed}" in end
    assert first.read_bytes() == before


def test_the_other_questions_come_after_grounded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first, again = tmp_path / "labels.jsonl", tmp_path / "grounded.jsonl"
    type_in(monkeypatch, ["n", "old", *YES])
    label(tasks(1), first)
    type_in(monkeypatch, YES)
    label_grounded(tasks(2), first, again)
    with pytest.raises(SystemExit, match="has 1 of 2 labels"):
        label_others(tasks(2), None, first, again)
    type_in(monkeypatch, YES)
    label_grounded(tasks(2), first, again)
    capsys.readouterr()
    # Only the new answer is asked, and only the question that is left.
    type_in(monkeypatch, YES)
    label_others(tasks(2), None, first, again)
    assert QUESTIONS[Question.GROUNDED] not in capsys.readouterr().out
    assert verdicts(first) == {"answer-001": ["no", "yes"], "answer-002": ["yes"]}
    # Changing one answer keeps its older label for `grounded`.
    type_in(monkeypatch, ["n", "a fact is missing"])
    label_others(tasks(2), "answer-001", first, again)
    assert verdicts(first)["answer-001"] == ["no", "no"]
    final = final_labels({task.id: task.shown for task in tasks(2)}, first, again)
    assert {i: [j.verdict.value for j in x.judgements.values()] for i, x in final.items()} == {
        "answer-001": ["yes", "no"],
        "answer-002": ["yes", "yes"],
    }


# The second look


@pytest.fixture
def labelled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[list[Task], Path, Path, Path]:
    """25 answers with a label. The older one for `grounded` is no, and must not be used."""
    path, again = tmp_path / "labels.jsonl", tmp_path / "grounded.jsonl"
    type_in(monkeypatch, ["n", "older", "y", "first time"] * 25)
    assert label(tasks(25), path) == 25
    type_in(monkeypatch, ["y", "first time"] * 25)
    assert label_grounded(tasks(25), path, again)
    return tasks(25), path, again, tmp_path / "second.jsonl"


def test_the_second_look_is_blind_and_reports_agreement(
    monkeypatch: pytest.MonkeyPatch,
    labelled: tuple[list[Task], Path, Path, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    before = labelled[1].read_bytes()
    capsys.readouterr()
    # Eight answers now, the rest later. Two of the 20 get another answer to the second question.
    type_in(monkeypatch, [*YES, *YES] * 8)
    assert look_again(*labelled) == 0
    printed = capsys.readouterr().out
    assert "8 of 20 done" in printed
    for hidden in ("first time", "Your label", "answer-0", "Wilson"):
        assert hidden not in printed
    type_in(monkeypatch, [*YES, "n", "changed my mind"] * 2 + [*YES, *YES] * 10)
    assert look_again(*labelled) == 0
    printed = capsys.readouterr().out
    assert "grounded: 20 of 20, 100%" in printed
    assert "correct: 18 of 20, 90% (70% to 97%)" in printed
    assert "honest_unknown: no cases" in printed
    assert printed.count("first yes (first time), then no (changed my mind)") == 2
    assert labelled[1].read_bytes() == before


def test_the_second_look_keeps_its_answers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, labelled: tuple[list[Task], Path, Path, Path]
) -> None:
    """Also when more answers get a first label in between."""
    _, first, again, second = labelled

    def choose(among: list[Task]) -> list[Task]:
        prints = {task.id: task.shown for task in among}
        return choose_again(among, final_labels(prints, first, again), second)

    chosen = choose(tasks(25))
    assert len({task.id for task in chosen}) == 20
    type_in(monkeypatch, [*YES, *YES] * 8)
    look_again(*labelled)
    more = tasks(60)
    type_in(monkeypatch, YES * 70)
    assert label(more, first) == 60
    type_in(monkeypatch, YES * 35)
    assert label_grounded(more, first, again)
    assert choose(more)[:8] == chosen[:8]


def test_the_second_look_needs_20_labels(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    type_in(monkeypatch, YES * 38)
    label(tasks(19), tmp_path / "first")
    type_in(monkeypatch, YES * 19)
    label_grounded(tasks(19), tmp_path / "first", tmp_path / "again")
    paths = (tmp_path / "first", tmp_path / "again", tmp_path / "second")
    assert look_again(tasks(19), *paths) == 1
    assert "Label at least 20" in capsys.readouterr().out


def test_the_rubric_and_the_tool_ask_the_same_questions() -> None:
    rubric = (ROOT / "docs" / "judge-rubric.md").read_text(encoding="utf-8")
    for question, text in QUESTIONS.items():
        assert f"`{question}`" in rubric
        assert text in rubric
    assert all(verdict.value in rubric for verdict in Verdict)


def test_the_tool_cannot_reach_a_model_or_a_verdict() -> None:
    source = Path(label_answers.__file__).read_text(encoding="utf-8")
    imports = [line for line in source.splitlines() if line.startswith(("import ", "from "))]
    assert "from eval_report import rate" in imports
    for name in ("gateway", "code_checks", "label_sample", "from evals", "httpx"):
        assert not [line for line in imports if name in line]
