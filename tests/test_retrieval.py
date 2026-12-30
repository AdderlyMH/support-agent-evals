"""The pull request check on the policy search, with recorded embeddings of the real model."""

import shutil
from pathlib import Path

import pytest
import retrieval
from evals import RECORDINGS, Recorded, load_baseline, run_case
from retrieval_experiments import SETTINGS, choose_setting, gains_needed, paired_interval
from retrieval_report import (
    CaseRetrieval,
    Retrieved,
    compare_retrieval,
    find_causes,
    mean_interval,
)

from support_agent_evals.faults import switch_on
from support_agent_evals.golden import load_cases, load_held_out
from support_agent_evals.policy_search import (
    CURRENT_SETTINGS,
    SearchSettings,
    embedded_passages,
    load_policies,
    split_passages,
)
from support_agent_evals.retrieval_scoring import Found, Search, score

BY_ID = {case.id: case for case in load_cases()}
PUBLIC = {"returns", "refunds", "warranty", "discounts"}


# The check


@pytest.mark.db
def test_check_passes_and_writes_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    files = (retrieval.BASELINE, retrieval.REPORT)
    before = [path.read_bytes() for path in files]
    assert retrieval.check() == 0
    assert "BLOCKING: 0" in capsys.readouterr().out
    assert [path.read_bytes() for path in files] == before


@pytest.mark.db
def test_outdated_policy_fails_the_check(capsys: pytest.CaptureFixture[str]) -> None:
    assert retrieval.check(switch_on("outdated_policy")) == 1
    blocking = capsys.readouterr().out.split("BLOCKING")[-1]
    for kind in ("customer", "agent"):
        line = next(x for x in blocking.splitlines() if x.startswith(f"  policy-02, {kind}: "))
        assert "recall was 1 of 1, now 0 of 1" in line
        assert "returned hidden passages: returns-2024" in line
        assert line.endswith("Not returned: returns")


@pytest.mark.db
def test_single_passage_fails_the_check(capsys: pytest.CaptureFixture[str]) -> None:
    assert retrieval.check(switch_on("single_passage")) == 1
    blocking = capsys.readouterr().out.split("BLOCKING")[-1]
    for kind in ("customer", "agent"):
        assert f"  policy-41, {kind}: recall was 2 of 2, now 1 of 2" in blocking
    assert "hidden" not in blocking


@pytest.mark.db
def test_check_fails_without_a_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "recordings"
    shutil.copytree(RECORDINGS, folder)
    (folder / "policy-02.jsonl").unlink()
    (folder / "retrieval" / "customer.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(retrieval, "RECORDINGS", folder)
    assert retrieval.check() == 1
    out = capsys.readouterr().out
    assert "policy-02, agent: no recording in policy-02.jsonl" in out
    assert "policy-02, customer: no recording in customer.jsonl" in out
    (folder / "policies.jsonl").unlink()
    assert retrieval.check() == 1
    assert "the policies cannot be indexed" in capsys.readouterr().out


@pytest.mark.db
def test_check_fails_when_the_report_was_edited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edited = tmp_path / "retrieval.md"
    edited.write_text("All is well.\n", encoding="utf-8")
    monkeypatch.setattr(retrieval, "REPORT", edited)
    assert retrieval.check() == 1


@pytest.mark.db
@pytest.mark.parametrize("case_id", ["multi_turn-10", "messy-16", "policy-41", "task-07"])
def test_the_agents_queries_are_the_searches_it_really_made(case_id: str) -> None:
    """They are read from the recordings. A replay of the whole agent must give the same."""
    case, recorded = BY_ID[case_id], Recorded(RECORDINGS)
    run, _ = run_case(case, recorded)
    calls = [c for a in run.answers for c in a.trace.tool_calls if c.name == "search_policy"]
    assert retrieval.agent_queries(case, recorded) == [call.arguments["query"] for call in calls]


# The comparison


def retrieved(*ids: str, query: str = "q", needs: tuple[tuple[str, ...], ...]) -> CaseRetrieval:
    searches = [Search(query=query, found=[Found(document_id=i) for i in ids])]
    return {"agent": Retrieved(searches=searches, score=score(searches, needs, PUBLIC))}


NEEDS = (("returns",), ("refunds", "shipping"))


@pytest.mark.parametrize(
    ("ids", "expected"),
    [
        (("returns", "discounts"), "recall was 2 of 2, now 1 of 2"),
        (("returns", "refunds", "discounts", "warranty"), "precision was 2 of 3, now 2 of 4"),
        (("discounts", "returns", "refunds"), "first right document was at 1, now at 2"),
        (("returns", "refunds", "returns-2024"), "returned hidden passages: returns-2024"),
    ],
)
def test_each_kind_of_drop_blocks(ids: tuple[str, ...], expected: str) -> None:
    before = {"x": retrieved("returns", "refunds", "discounts", needs=NEEDS)}
    assert compare_retrieval(before, before, {"x": NEEDS}).blocking == []
    now = {"x": retrieved(*ids, needs=NEEDS)}
    (line,) = compare_retrieval(before, now, {"x": NEEDS}).blocking
    assert expected in line


def test_a_better_search_and_a_known_miss_do_not_block() -> None:
    before = {"x": retrieved("discounts", "returns", needs=NEEDS)}
    better = compare_retrieval(before, {"x": retrieved("returns", needs=NEEDS)}, {"x": NEEDS})
    assert (better.blocking, len(better.fixed)) == ([], 1)
    assert better.known == ["x, agent: not returned: refunds or shipping"]


def test_a_case_or_a_query_cannot_change_unseen() -> None:
    case = {"x": retrieved("returns", needs=NEEDS)}
    assert compare_retrieval(case, {}, {}).blocking
    assert compare_retrieval({}, case, {"x": NEEDS}).blocking
    other = {"x": retrieved("returns", query="other", needs=NEEDS)}
    assert compare_retrieval(case, other, {"x": NEEDS}).blocking
    silent: dict[str, CaseRetrieval] = {"x": {"agent": Retrieved()}}
    assert compare_retrieval(case, silent, {"x": NEEDS}).blocking


# Why a case failed


def test_causes_are_kept_apart() -> None:
    graded = load_baseline()
    assert graded is not None
    case = BY_ID["policy-41"]  # Needs returns, and refunds or shipping. It cites nothing.
    result = graded.cases[case.id]

    def causes(*ids: str, **problems: str) -> tuple[object, ...]:
        changed = result.model_copy(deep=True)
        for name, problem in problems.items():
            changed.checks[name] = changed.checks["expected_citations"]
            changed.problems[name] = (problem,)
        searches = [Search(query="q", found=[Found(document_id=i) for i in ids])] if ids else []
        c = find_causes(case, changed, searches)
        return c.never_searched, c.not_retrieved, c.not_cited, c.still_wrong

    either = "refunds or shipping"
    assert causes("returns", "shipping") == (False, (), ("returns", either), ())
    assert causes("returns") == (False, (either,), ("returns",), ())
    assert causes() == (True, ("returns", either), (), ())
    wrong = causes("returns", "refunds", refund_rows="paid twice")
    assert wrong == (False, (), ("returns", either), ("`refund_rows`: paid twice",))
    # If something was not retrieved, code cannot say that the reply is wrong all the same.
    assert causes("returns", refund_rows="paid twice")[3] == ()


# Settings


def test_the_other_ways_to_split_keep_all_the_words() -> None:
    for policy in load_policies():
        sections = " ".join(text for _, text in split_passages(policy)).split()
        paragraphs = " ".join(text for _, text in split_passages(policy, "paragraph")).split()
        assert paragraphs == sections
        ((heading, whole),) = split_passages(policy, "document")
        assert heading == ""
        assert set(sections) <= set(whole.split())
    counts = [
        len(embedded_passages(SearchSettings(split=split)))
        for split in ("document", "section", "paragraph")
    ]
    assert counts == sorted(set(counts))
    assert {title for title, _ in embedded_passages(SearchSettings(title=False))} == {"none"}


def test_each_experiment_changes_one_setting() -> None:
    assert SETTINGS["current"] == CURRENT_SETTINGS == SearchSettings()
    for name, settings in SETTINGS.items():
        changed = [k for k, v in vars(settings).items() if v != vars(CURRENT_SETTINGS)[k]]
        assert len(changed) == (name != "current")


def runs(gained: int, lost: int, total: int = 48) -> dict[str, dict[str, CaseRetrieval]]:
    """The current setting misses the first cases, and another one finds them but loses the last."""
    need = (("returns",),)

    def case(found: bool) -> CaseRetrieval:
        one = retrieved("returns" if found else "discounts", needs=need)["agent"]
        return {"agent": one, "customer": one}

    current = {str(i): case(i >= gained) for i in range(total)}
    other = {str(i): case(i < total - lost) for i in range(total)}
    return {name: other if name == "6 passages" else current for name in SETTINGS}


def test_only_a_clear_gain_without_a_loss_is_chosen() -> None:
    needed = gains_needed(48)
    assert choose_setting(runs(needed, 0)) == "6 passages"
    assert choose_setting(runs(needed - 1, 0)) == "current"
    assert choose_setting(runs(needed + 5, 1)) == "current"


def test_intervals() -> None:
    low, high = paired_interval(0, 0, 48)
    assert low == -high < 0  # No change in a small sample is not proof of no difference.
    low, high = paired_interval(9, 1, 48)
    assert (round(low, 3), round(high, 3)) == (0.038, 0.282)
    assert paired_interval(9, 1, 48, 0.99)[0] < low
    assert mean_interval([1.0] * 5) == (1, 1)
    low, high = mean_interval([0.0, 1.0] * 20)
    assert 0.3 < low < 0.4 < 0.6 < high < 0.7
    assert mean_interval([0.0, 1.0] * 20) == (low, high)
    with pytest.raises(ValueError, match="no cases"):
        mean_interval([])


def test_the_experiments_never_show_a_held_out_case() -> None:
    text = retrieval.EXPERIMENTS.read_text(encoding="utf-8")
    assert not [case_id for case_id in load_held_out() if case_id in text]
