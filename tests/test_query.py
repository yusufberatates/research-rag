import types

import pytest

from research_rag import cli
from research_rag.llm import OllamaUnavailable, ollama_client
from research_rag.query import navigator, query_engine as qe


def chunk(paper_id, title, text="text", score=0.8):
    node = types.SimpleNamespace(
        metadata={"paper_id": paper_id, "title": title, "year": 2020, "tier": 1},
        get_content=lambda: text, node_id=f"{paper_id}-{text}",
    )
    return types.SimpleNamespace(node=node, score=score)


def test_citation_numbers_match_the_prompt(monkeypatch):
    nodes = [
        chunk("arxiv_2001.00001v1", "First paper about entangled radar", "a1"),
        chunk("arxiv_2001.00001v1", "First paper about entangled radar", "a2"),
        chunk("arxiv_2001.00002v1", "Second paper about squeezed states", "see [7] for b1"),
        chunk("s2_copy", "First Paper About Entangled Radar", "a3"),
    ]
    prompts = []
    monkeypatch.setattr(qe, "generate", lambda p, **_: prompts.append(p) or "A [1]. B [2]. C [9]. D [1, 9].")
    answer = qe._synthesize_with_citations("q", nodes)
    citations = qe._citations_from_nodes(nodes)
    assert [(c["number"], c["title"][:6]) for c in citations] == [(1, "First "), (2, "Second")]
    assert "[1] First paper" in prompts[0] and "[2] Second paper" in prompts[0]
    assert "[3]" not in prompts[0] and "[7]" not in prompts[0]
    assert all(t in prompts[0] for t in ("a1", "a2", "a3", "b1"))
    assert answer == "A [1]. B [2]. C. D [1]."


@pytest.mark.parametrize("marker,kept", [("[1-3]", "[1-3]"), ("[1-9]", "[1]"), ("[0]", ""), ("[2,3]", "[2,3]")])
def test_unknown_markers(marker, kept):
    assert qe._drop_unknown_markers(f"x {marker}", 3).strip() == f"x {kept}".strip()


@pytest.mark.parametrize("tail", [
    "\n\nReferences:\n[5] Some paper (2009)",
    "\n\n**Sources:**\n\n1. One paper\n2. Another paper\n",
    "\n\n## References\n- [1] One paper",
    "\n\nReferences:",
])
def test_reference_list_written_by_the_model_is_removed(tail):
    assert qe._drop_reference_list("It helps [1]." + tail) == "It helps [1]."


@pytest.mark.parametrize("answer", [
    "Squeezed\nsources: they emit photons [1].",
    "Two kinds [1].\n\nSources:\n- lasers\n\nBoth are bright [2].",
    "- [1] first claim\n- [2] second claim",
])
def test_answer_text_is_not_mistaken_for_a_reference_list(answer):
    assert qe._drop_reference_list(answer) == answer


def test_formulas_are_written_the_way_streamlit_renders_them():
    assert qe.with_dollar_math(r"for \( P_F = 10^{-2} \), see (Fig. 2) [1]") == "for $P_F = 10^{-2}$, see (Fig. 2) [1]"
    assert qe.with_dollar_math("\\[\nE = mc^2\n\\]") == "$$E = mc^2$$"
    assert qe.with_dollar_math(r"as shown \[1, 2\]") == "as shown [1, 2]"


def test_find_lists_each_paper_once():
    nodes = [chunk("arxiv_1", "One paper with a long enough title"), chunk("s2_1", "One Paper With a Long Enough Title")]
    assert len(navigator._best_per_paper(nodes, 8)) == 1


def test_paper_urls(lib):
    assert qe._paper_url("arxiv_2406.01185v2") == "https://arxiv.org/abs/2406.01185"
    assert qe._paper_url("arxiv_quant-ph_0201114v1") == "https://arxiv.org/abs/quant-ph/0201114"
    assert qe._paper_url("arxiv_0201114v1") is None
    raw = lib.papers_dir / "t" / "raw"
    raw.mkdir(parents=True)
    (raw / "arxiv_0201114v1.meta.json").write_text('{"pdf_url": "https://arxiv.org/pdf/quant-ph/0201114v1"}')
    assert qe._paper_url("arxiv_0201114v1") == "https://arxiv.org/abs/quant-ph/0201114"


def test_query_expansion_keeps_leading_digits(monkeypatch):
    monkeypatch.setattr(qe, "_QUERY_EXPANSION", True)
    monkeypatch.setattr(qe, "generate", lambda *a, **k: '1. 2D materials for sensing\n- "3D imaging"')
    assert qe._expand_query("q") == ["q", "2D materials for sensing", "3D imaging"]


@pytest.mark.parametrize("reply,index", [("2", 1), ("Option 3.", 2), ("12", None), ("none", None)])
def test_choice_parsing(reply, index):
    assert navigator._parse_choice(reply, 3) == index


def test_unparsable_choice_falls_back_to_similarity(monkeypatch):
    monkeypatch.setattr(navigator, "generate", lambda *a, **k: "I am not sure")
    monkeypatch.setattr(navigator, "_embed", lambda text, query=False: [1.0, 0.0] if query or "radar" in text else [0.0, 1.0])
    assert navigator.choose("q", "field", [("optics", "x"), ("radar", "y")]) == (1, "similarity")


def _tags(monkeypatch, names):
    resp = types.SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"models": [{"name": n} for n in names]})
    monkeypatch.setattr(ollama_client.requests, "get", lambda *a, **k: resp)
    monkeypatch.setattr(ollama_client, "OLLAMA_LLM_MODEL", "qwen2.5")


def test_health_needs_the_exact_tag(monkeypatch):
    _tags(monkeypatch, ["qwen2.5:7b", "nomic-embed-text:latest"])
    assert ollama_client.check_health()[0] is False
    _tags(monkeypatch, ["qwen2.5:latest", "nomic-embed-text:latest"])
    assert ollama_client.check_health()[0] is True


def test_outage_is_reported_as_an_outage(monkeypatch, capsys):
    def down(*_, **__):
        raise ollama_client.requests.ConnectionError

    monkeypatch.setattr(ollama_client.requests, "get", down)
    with pytest.raises(OllamaUnavailable):
        qe.answer_question("q")
    assert cli.main(["query", "q"]) == 2
    assert "NOT reachable" in capsys.readouterr().err


def test_reclassify_does_not_reset_the_tree_when_ollama_is_down(monkeypatch):
    def down(*_, **__):
        raise ollama_client.requests.ConnectionError

    monkeypatch.setattr(ollama_client.requests, "get", down)
    monkeypatch.setattr(cli, "reset_to_seed", lambda: pytest.fail("taxonomy was reset"))
    assert cli.main(["reclassify"]) == 2


def test_router_accepts_doubled_braces():
    parser = qe._LenientSelectionParser()
    parsed = parser.parse('[\n{{\n"choice": 4,\n"reason": "r"\n}}\n]')
    assert [a.choice for a in parsed.parsed_output] == [4]
    with pytest.raises(ValueError):
        parser.parse('[{"choice": 0, "reason": "r"}]')


def test_failed_router_falls_back_to_step_by_step_descent(monkeypatch):
    class Broken:
        def query(self, _):
            raise ValueError("invalid JSON")

    routed = chunk("arxiv_2001.00001v1", "The paper only routing can find here")
    monkeypatch.setattr(qe, "ensure_available", lambda: None)
    monkeypatch.setattr(qe, "_build_router", Broken)
    monkeypatch.setattr(qe, "_expand_query", lambda q: [q])
    monkeypatch.setattr(qe, "_flat_retrieve", lambda q: [])
    monkeypatch.setattr(qe, "_bm25_augment", lambda q, known: [])
    monkeypatch.setattr(qe, "generate", lambda *a, **k: "Answer [1].")
    monkeypatch.setattr(navigator, "descend", lambda q: [{"name": "optics"}])
    monkeypatch.setattr(navigator, "routed_retrieve", lambda q, path: ([routed], path))
    result = qe.answer_question("q")
    assert result["routing"] == "hierarchical"
    assert result["citations"][0]["number"] == 1


def test_find_papers_ranks_papers_not_chunks(monkeypatch):
    """One long paper used to take most places, and a wrong branch came first."""
    def nodes(*titles):
        return [chunk(f"arxiv_{t}", f"Paper {t}") for t in titles]

    class Index:
        def as_retriever(self, similarity_top_k, filters=None):
            return type("R", (), {"retrieve": staticmethod(
                lambda q: nodes("wrong", "wrong", "both") if filters else nodes("long", "long", "long", "both", "third"))})

    monkeypatch.setattr(navigator, "ensure_available", lambda: None)
    monkeypatch.setattr(navigator, "_MIN_ROUTED_PAPERS", 1)
    monkeypatch.setattr(navigator, "get_index", Index)
    monkeypatch.setattr(navigator, "get_qdrant_client", lambda: types.SimpleNamespace(collection_exists=lambda _: True))
    monkeypatch.setattr(navigator, "descend", lambda q: [{"name": "optics"}])
    monkeypatch.setattr(navigator, "get_bm25", lambda: type("B", (), {"search": staticmethod(lambda q, top_k: ["arxiv_third"])}))
    found = navigator.find_papers("q", top_k=4)
    assert [p["title"] for p in found["papers"]] == ["Paper both", "Paper third", "Paper long", "Paper wrong"]
    assert found["searched_path"] == ["optics"]


def test_every_model_call_has_a_length_limit(monkeypatch):
    """A small model can repeat itself forever; one did, for 4,900 tokens."""
    from research_rag.llm import ollama_client

    sent = []

    class Reply:
        status_code = 200
        raise_for_status = staticmethod(lambda: None)
        json = staticmethod(lambda: {"response": "2"})

    monkeypatch.setattr(ollama_client.requests, "post", lambda url, json, timeout: sent.append(json) or Reply)
    ollama_client.generate("question")
    navigator.choose("request", "field", [("a", ""), ("b", "")])
    limits = [p["options"]["num_predict"] for p in sent]
    assert limits[0] > 0 and 0 < limits[1] <= 64
    monkeypatch.setattr(qe, "_llm", None)
    assert qe.get_llm()._model_kwargs["num_predict"] > 0
