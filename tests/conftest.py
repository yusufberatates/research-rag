"""Offline fixtures: a throwaway library in a temp folder, with a fake LLM and
fake embeddings. No test touches ``data/``, Ollama or the internet."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def no_real_store(tmp_path, monkeypatch):
    """A test that forgets the ``store`` fixture gets an empty store, never the
    one in ``data/``."""
    from research_rag.indexing import vector_store

    monkeypatch.setattr(vector_store, "QDRANT_PATH", str(tmp_path / "empty_store"))
    monkeypatch.setattr(vector_store, "_client", None)


@pytest.fixture
def lib(tmp_path, monkeypatch):
    from research_rag import library

    test_lib = library.Library(
        slug="testlib", name="Test", descriptor="d",
        papers_dir=tmp_path / "papers", taxonomy_path=tmp_path / "taxonomy.json",
        collection="test", seed_fields={"optics": "about optics", "radar": "about radar"},
        tier_by_field={"optics": 1, "radar": 2},
    )
    monkeypatch.setitem(library._cache, "testlib", test_lib)
    monkeypatch.setattr(library, "_active_slug", "testlib")
    return test_lib


@pytest.fixture
def store(lib, tmp_path, monkeypatch):
    """A real embedded Qdrant store in a temp folder, with mock embeddings."""
    from llama_index.core import MockEmbedding, Settings
    from qdrant_client import QdrantClient

    from research_rag.indexing import hierarchical_index, vector_store

    client = QdrantClient(path=str(tmp_path / "qdrant"))
    monkeypatch.setattr(vector_store, "_client", client)
    monkeypatch.setattr(hierarchical_index, "_indexes", {})
    previous = Settings.embed_model
    Settings.embed_model = MockEmbedding(embed_dim=8)
    yield client
    Settings.embed_model = previous
    client.close()


@pytest.fixture
def add_record(lib):
    def _add(paper_id, topic="t", path=("optics", "lenses", "general"), **extra):
        record = {
            "paper_id": paper_id, "title": f"Title of {paper_id}", "authors": ["A. Author"],
            "year": 2020, "abstract": "", "summary": "s", "full_text": "some text " * 40,
            "topic": topic, "tier": 1, "field": path[0], "subfield": path[1],
            "subsubfield": path[2], **extra,
        }
        out = lib.papers_dir / topic / "extracted" / f"{paper_id}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record), encoding="utf-8")
        return record

    return _add
