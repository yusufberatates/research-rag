"""Bugs found in the code review of January 2027, one test each."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import requests

from research_rag.downloader import arxiv_client, downloader, semantic_scholar_client as s2
from research_rag.security import is_domain_allowed

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("url", [
    r"https://evil.example\@arxiv.org/x.pdf",  # requests contacts evil.example
    "https://arxiv.org@evil.example/x.pdf",
    "ftp://arxiv.org/x.pdf",
    "https://[broken/x.pdf",
    "",
])
def test_whitelist_judges_the_host_that_is_really_contacted(url):
    assert not is_domain_allowed(url)


def test_main_switches_to_the_venv(tmp_path):
    """On Linux the venv's python is a link to the system one, so comparing the
    two files says "already there" when it is not."""
    shutil.copy(ROOT / "main.py", tmp_path)
    (tmp_path / "research_rag").mkdir()
    (tmp_path / "research_rag" / "__init__.py").write_text("")
    (tmp_path / "research_rag" / "cli.py").write_text("import sys\ndef main():\n    print(sys.prefix)\n")
    base = getattr(sys, "_base_executable", sys.executable)
    subprocess.run([base, "-m", "venv", "--without-pip", str(tmp_path / ".venv")], check=True)
    out = subprocess.run([base, str(tmp_path / "main.py")], capture_output=True, text=True, timeout=60)
    assert Path(out.stdout.strip()).name == ".venv", out.stderr


def test_find_papers_before_anything_is_indexed(store, lib, monkeypatch):
    from research_rag.query import bm25_index, navigator

    monkeypatch.setattr(bm25_index, "_corpora", {})
    monkeypatch.setattr(navigator, "ensure_available", lambda: None)
    monkeypatch.setattr(navigator, "descend", lambda _: [{"name": "optics"}])
    found = navigator.find_papers("lenses")
    assert found["papers"] == [] and "No papers indexed" in found["note"]


@pytest.mark.parametrize("status, down", [(400, False), (429, True), (503, True)])
def test_one_rejected_search_does_not_switch_semantic_scholar_off(monkeypatch, status, down):
    sent = {}

    def fail(url, params, **_):
        sent.update(params)
        resp = requests.Response()
        resp.status_code = status
        raise requests.HTTPError(str(status), response=resp)

    monkeypatch.setattr(s2, "_get_with_backoff", fail)
    monkeypatch.setattr(s2, "_s2_search_down", False)
    assert s2.search("lens", max_results=500) == []
    assert s2._s2_search_down is down
    assert sent["limit"] == 100  # the most the API accepts


def test_each_fetch_tries_semantic_scholar_again(lib, monkeypatch):
    from research_rag import pipeline

    monkeypatch.setattr(s2, "_s2_search_down", True)
    pipeline.run_fetch([], on_progress=lambda *_: None)
    assert s2._s2_search_down is False


def test_s2_entries_without_id_or_author_name():
    item = {"title": "T", "openAccessPdf": {"url": "https://arxiv.org/pdf/1"}, "authors": [{"name": None}, {"name": "B"}]}
    assert s2._paper_from_item({**item, "paperId": None}) is None
    assert s2._paper_from_item({**item, "paperId": "x"}).authors == ["B"]


def test_unreadable_arxiv_reply_does_not_stop_the_fetch(monkeypatch):
    class Reply:
        status_code, content = 200, b"<html><br></html>"

        def raise_for_status(self):
            pass

    monkeypatch.setattr(arxiv_client, "guarded_get", lambda *a, **k: Reply())
    monkeypatch.setattr(arxiv_client.arxiv_api_limiter, "acquire", lambda: None)
    assert downloader._search_candidates("lens", 5, True, False) == []


def test_very_long_search_text_is_a_valid_folder(lib):
    from research_rag.storage import extracted_json_path, topic_slug, write_json

    write_json(extracted_json_path("many words " * 40, "s2_1"), {})
    assert topic_slug("quantum radar") == "quantum_radar"


def test_field_line_is_read_in_any_case(lib, monkeypatch):
    from research_rag.classifier import relevance

    monkeypatch.setattr(relevance, "generate", lambda *a, **k: "Relevant: yes\nField: radar")
    assert relevance.judge_relevance("t", "a") == (True, "radar")


def test_ctrl_c_ends_a_command_without_a_traceback(lib, monkeypatch, capsys):
    from research_rag import cli

    def interrupted(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "cmd_taxonomy", interrupted)
    monkeypatch.setattr(cli, "set_active", lambda _: None)
    assert cli.main(["taxonomy"]) == 130


def test_second_library_with_the_same_folder_is_refused(tmp_path, monkeypatch):
    """Names without Latin letters all become the folder "library"."""
    from research_rag import library

    monkeypatch.setattr(library, "LIBRARIES_DIR", tmp_path)
    monkeypatch.setattr(library, "_cache", {})
    library.create_library("光学", "optics", {"lenses": "d"})
    library.create_library("光学", "optics, edited", {"lenses": "d"})  # same name: an update
    with pytest.raises(ValueError, match="光学"):
        library.create_library("化学", "chemistry", {"acids": "d"})
    assert library.load_library("library").descriptor == "optics, edited"
    assert [p.name for p in (tmp_path / "library").glob("library.json*")] == ["library.json"]
