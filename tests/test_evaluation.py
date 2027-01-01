"""The retrieval experiment: fair lists, a blind sheet, correct scores."""
import json

import pytest

from evaluation import evaluate as ev

RUNS = {"model": "m", "papers": 3, "questions": {"q01": {
    "steps": [{"name": "optics"}, {"name": "lenses"}, {"name": "general"}], "branch": ["optics"],
    "lists": {"tree": ["c"], "vector": ["a", "b"], "bm25": ["b"], "vector_bm25": ["b", "a"], "find": ["a", "c"]}}}}


def test_metrics_by_hand():
    marks = {"a": 2, "b": 0, "c": 1, "d": 1}
    got = ev.metrics(["b", "a", "c"], marks, k=4)
    assert got["precision"] == 0.5  # an unfilled place counts as a miss
    assert got["recall"] == pytest.approx(2 / 3)
    assert got["ndcg"] == pytest.approx((2 / 1.58496 + 1 / 2) / (2 + 1 / 1.58496 + 1 / 2), abs=1e-4)
    assert ev.metrics(["a", "c", "d"], marks, k=4)["ndcg"] == 1


def test_agreement_by_hand():
    a, b = {"q": {"w": 2, "x": 1, "y": 0, "z": 0}}, {"q": {"w": 2, "x": 0, "y": 0, "z": 1}}
    # observed distance 2/4; by chance (1/4, 1/4, 1/2 for each judge) 14/16
    assert ev.agreement(a, b) == {"papers": 4, "same_mark": 0.5, "same_side": 0.5, "weighted_kappa": round(1 - 0.5 / 0.875, 3)}


def test_marks_must_fit_the_sheet_and_unfinished_questions_are_left_out():
    papers = {"q01": ["a", "b"], "q02": ["c", "d"]}
    assert ev.parse_marks("q01:20\nq02:1-", papers) == {"q01": {"a": 2, "b": 0}}
    with pytest.raises(ValueError):
        ev.parse_marks("q01:201", papers)


def test_sheet_is_blind_and_scores_come_back(lib, add_record, tmp_path, monkeypatch, capsys):
    from contextlib import nullcontext

    monkeypatch.setattr("research_rag.library.use_library", lambda slug: nullcontext())
    for name, value in (("WORK", tmp_path), ("ROOT", tmp_path), ("RESULTS", tmp_path / "r.json"), ("QUESTIONS", tmp_path / "q.json")):
        monkeypatch.setattr(ev, name, value)
    (tmp_path / "q.json").write_text(json.dumps({"library": "testlib", "questions": [{"id": "q01", "field": "optics", "question": "Why <b>?"}]}))
    (tmp_path / "runs.json").write_text(json.dumps(RUNS))
    for pid in "abc":
        add_record(pid, path=("radar" if pid == "c" else "optics", "lenses", "general"), abstract="An abstract.")
    ev.sheet()
    page = (tmp_path / "marking_sheet.html").read_text(encoding="utf-8")
    assert page.count("<article>") == 3 and "Why &lt;b&gt;?" in page
    assert not any(word in page for word in ("lenses", "optics", "bm25", *ev.METHODS.values()))

    order = ev.pool(RUNS)["q01"]
    (tmp_path / "marks.txt").write_text("q01:" + "".join({"a": "2", "b": "0", "c": "1"}[p] for p in order))
    everything = ev.score_all({"person": str(tmp_path / "marks.txt"), "other": str(tmp_path / "marks.txt")})
    assert everything["agreement"]["person / other"]["weighted_kappa"] == 1
    result = everything["judges"]["person"]
    assert result["methods"]["find"] == {"precision": 0.25, "recall": 1.0, "ndcg": 1.0}
    assert result["methods"]["bm25"]["recall"] == 0
    assert result["routing"]["main field"] == {"reached_a_relevant_paper": 1.0, "share_of_relevant_papers": 0.5}
