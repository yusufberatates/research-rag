import importlib
import json

import pytest
import requests

from research_rag.downloader.semantic_scholar_client import SemanticScholarPaper
from research_rag.ingest import nightly

# The package re-exports the function under the same name as the module.
sb = importlib.import_module("research_rag.ingest.snowball")


def ref(i):
    return SemanticScholarPaper(f"s2_{i}", f"Referenced paper number {i} with a long title", [], "", 2020, "https://arxiv.org/x")


@pytest.fixture
def run(lib, add_record, tmp_path, monkeypatch):
    add_record("arxiv_2001.00001v1")
    monkeypatch.setattr(nightly, "NIGHTLY_CHECKPOINT_PATH", tmp_path / "ck.json")
    monkeypatch.setattr(nightly, "NIGHTLY_LOG_PATH", tmp_path / "n.log")
    monkeypatch.setattr(nightly.NightlyController, "notify", lambda *a: None)
    monkeypatch.setattr(nightly.NightlyController, "throttle", lambda *a: None)
    monkeypatch.setattr(sb, "judge_relevance", lambda t, a: (True, "optics"))
    monkeypatch.setattr(
        sb.semantic_scholar_client, "get_references",
        lambda r, limit: [ref(1), ref(2), ref(3)] if r.startswith("ARXIV") else [],
    )

    def _run(ingest, **kw):
        monkeypatch.setattr(sb, "_ingest_candidate", ingest)
        return sb.snowball(tier=1, max_papers=0, nightly=nightly.NightlyController("snowball"), **kw)

    return _run


RESULT = {"field": "optics", "subfield": "s", "subsubfield": "g", "tier": 1}


def test_interrupt_then_resume_loses_nothing(run):
    done = []

    def interrupted(cand, tier):
        if cand["paper_id"] == "s2_2":
            raise KeyboardInterrupt
        done.append(cand["paper_id"])
        return RESULT

    assert run(interrupted)["interrupted"]
    assert run(lambda c, t: done.append(c["paper_id"]) or RESULT)["ingested"] == 3
    assert done == ["s2_1", "s2_2", "s2_3"]


def test_outage_keeps_the_queue(run, monkeypatch):
    def offline(ref, limit):
        raise requests.ConnectionError("no internet")

    working = sb.semantic_scholar_client.get_references
    monkeypatch.setattr(sb.semantic_scholar_client, "get_references", offline)
    assert run(lambda c, t: RESULT)["interrupted"]
    monkeypatch.setattr(sb.semantic_scholar_client, "get_references", working)
    assert run(lambda c, t: RESULT)["ingested"] == 3


def test_one_failed_lookup_is_tried_again(run, monkeypatch):
    working, calls = sb.semantic_scholar_client.get_references, []

    def flaky(ref, limit):
        calls.append(ref)
        if len(calls) == 1:
            raise requests.Timeout("slow")
        return working(ref, limit)

    monkeypatch.setattr(sb.semantic_scholar_client, "get_references", flaky)
    assert run(lambda c, t: RESULT)["ingested"] == 3


def test_one_bad_paper_is_skipped(run):
    def ingest(cand, tier):
        if cand["paper_id"] == "s2_2":
            raise ValueError("damaged PDF")
        return RESULT

    assert run(ingest)["ingested"] == 2


def test_checkpoints_are_separate_per_library(lib, tmp_path, monkeypatch):
    monkeypatch.setattr(nightly, "NIGHTLY_CHECKPOINT_PATH", tmp_path / "ck.json")
    (tmp_path / "ck.json").write_text(json.dumps({"job": "snowball", "queue": ["other library"]}))
    assert nightly.NightlyController("snowball").load_checkpoint() is None
