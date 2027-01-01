import types

import pytest

from evaluation.threshold import mistakes
from research_rag.query import navigator, query_engine as qe


def chunk(score):
    node = types.SimpleNamespace(metadata={"paper_id": "p", "title": "T"}, get_content=lambda: "text", node_id="n")
    return types.SimpleNamespace(node=node, score=score)


@pytest.fixture
def ask(monkeypatch):
    """Ask with a given best score; returns the result and the model steps used."""
    steps = []

    class Engine:
        def query(self, question):
            steps.append("route")
            return types.SimpleNamespace(source_nodes=[])

    def _ask(nodes):
        monkeypatch.setattr(qe, "_flat_retrieve", lambda q: nodes)
        return qe.answer_question("q"), steps

    monkeypatch.setattr(qe, "ensure_available", lambda: None)
    monkeypatch.setattr(qe, "_build_router", Engine)
    monkeypatch.setattr(qe, "_expand_query", lambda q: steps.append("expand") or [q])
    monkeypatch.setattr(qe, "_bm25_augment", lambda queries, covered: [chunk(0.5)])
    monkeypatch.setattr(qe, "_synthesize_with_citations", lambda q, nodes: steps.append("write") or "answer")
    return _ask


def test_question_outside_the_library_is_refused_before_any_model_step(ask):
    result, steps = ask([chunk(0.55)])
    assert "No sufficiently relevant papers" in result["answer"] and "English" in result["answer"]
    assert result["citations"] == [] and steps == []


def test_question_inside_the_library_is_answered(ask):
    result, steps = ask([chunk(0.65)])
    assert result["answer"] == "answer" and steps == ["expand", "route", "write"]


def test_failed_vector_search_is_not_called_irrelevant(ask):
    assert ask([])[0]["answer"] == "answer"


@pytest.mark.parametrize("score, warned", [(0.55, True), (0.65, False)])
def test_find_papers_warns_about_weak_matches(monkeypatch, score, warned):
    monkeypatch.setattr(navigator, "ensure_available", lambda: None)
    monkeypatch.setattr(navigator, "descend", lambda q: [])
    monkeypatch.setattr(navigator, "_search", lambda *a: ({"vector": [chunk(score)], "tree": [], "bm25": []}, []))
    found = navigator.find_papers("q")
    assert len(found["papers"]) == 1 and bool(found["note"]) is warned


def test_mistakes_are_counted_per_group():
    scores = {"in_library": [0.5, 0.7], "near": [0.5, 0.7, 0.6]}
    assert mistakes(scores, 0.6) == {"in_library": 1, "near": 2}
