import pytest
import requests

from research_rag.downloader import arxiv_client, downloader, semantic_scholar_client as s2
from research_rag.paper_ids import arxiv_id_from_paper_id, identity_keys, make_arxiv_paper_id
from research_rag.security import DomainNotAllowedError, guarded_get, http, is_domain_allowed


class FakeResponse:
    def __init__(self, url="", status=200, headers=None, body=b"", data=None):
        self.url, self.status_code, self.headers = url, status, headers or {}
        self.content, self._data = body, data
        self.is_redirect = "location" in self.headers

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def close(self):
        pass

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code), response=self)

    def iter_content(self, chunk_size):
        yield self.content

    def json(self):
        return self._data


def test_whitelist_rejects_lookalike_hosts():
    assert is_domain_allowed("https://export.arxiv.org/api")
    for url in ("https://evilarxiv.org/x", "https://arxiv.org.evil.com/x", "file:///etc/passwd"):
        assert not is_domain_allowed(url)


def test_redirect_to_unlisted_host_is_never_contacted(monkeypatch):
    contacted = []

    def fake_get(url, **kwargs):
        assert kwargs["allow_redirects"] is False
        contacted.append(url)
        return FakeResponse(url, 302, {"location": "https://evil.example/x.pdf"})

    monkeypatch.setattr(http.requests, "get", fake_get)
    with pytest.raises(DomainNotAllowedError):
        guarded_get("https://arxiv.org/pdf/1")
    assert contacted == ["https://arxiv.org/pdf/1"]


def test_redirect_within_whitelist_is_followed_without_leaking_key(monkeypatch):
    sent = []

    def fake_get(url, headers=None, **_):
        sent.append((url, dict(headers)))
        if len(sent) == 1:
            return FakeResponse(url, 301, {"location": "https://arxiv.org/pdf/2"})
        return FakeResponse(url)

    monkeypatch.setattr(http.requests, "get", fake_get)
    guarded_get("https://api.semanticscholar.org/a", headers={"x-api-key": "k"})
    assert sent[1] == ("https://arxiv.org/pdf/2", {})


@pytest.mark.parametrize("ctype,body,ok", [
    ("application/pdf", b"%PDF-1.7 ...", True),
    ("application/pdf", b"<html>", False),
    ("text/html", b"%PDF-1.7", False),
])
def test_only_real_pdfs_are_saved(tmp_path, monkeypatch, ctype, body, ok):
    monkeypatch.setattr(
        downloader, "guarded_get",
        lambda url, **_: FakeResponse(url, headers={"Content-Type": ctype}, body=body),
    )
    dest = tmp_path / "p.pdf"
    assert downloader._download_pdf("https://arxiv.org/pdf/1", dest) is ok
    assert dest.exists() is ok
    assert not list(tmp_path.glob("*.part"))


def test_arxiv_query_requires_every_word():
    assert arxiv_client.build_search_query("freeform lens", ["physics.optics"]) == (
        "(cat:physics.optics) AND (all:freeform AND all:lens)"
    )


ENTRY = """<entry xmlns="http://www.w3.org/2005/Atom"><id>{id}</id><title>T</title>
<summary>s</summary><published>2002-01-24T00:00:00Z</published></entry>"""


def test_arxiv_old_ids_keep_archive_and_errors_are_not_papers(monkeypatch):
    feed = "<feed>" + ENTRY.format(id="http://arxiv.org/abs/quant-ph/0201114v1") + ENTRY.format(
        id="http://arxiv.org/api/errors#bad_query") + "</feed>"
    monkeypatch.setattr(
        arxiv_client, "guarded_get", lambda *a, **k: FakeResponse(body=feed.encode())
    )
    papers = arxiv_client._run_search("q", 5)
    assert [p.paper_id for p in papers] == ["arxiv_quant-ph_0201114v1"]
    assert arxiv_id_from_paper_id(papers[0].paper_id) == "quant-ph/0201114"
    assert s2.paper_ref(papers[0].paper_id) == "ARXIV:quant-ph/0201114"


@pytest.mark.parametrize("arxiv_id,base", [
    ("2406.01185v2", "2406.01185"), ("solv-int/9901001v1", "solv-int/9901001"),
    ("math.GT/0309136", "math.GT/0309136"),
])
def test_arxiv_id_round_trip(arxiv_id, base):
    assert arxiv_id_from_paper_id(make_arxiv_paper_id(arxiv_id)) == base


def test_s2_null_data_is_an_empty_list(monkeypatch):
    monkeypatch.setattr(s2, "_get_with_backoff", lambda *a, **k: FakeResponse(data={"data": None}))
    monkeypatch.setattr(s2.time, "sleep", lambda _: None)
    assert s2.get_references("ARXIV:1") == []
    assert s2.search("q") == []


def test_preprint_and_s2_copy_are_the_same_paper(lib, add_record):
    add_record("arxiv_2403.15217v1", title="A traveling-wave amplifier study")
    copies = [
        {"paper_id": "s2_a", "pdf_url": "https://arxiv.org/pdf/2403.15217", "title": "x"},
        {"paper_id": "s2_b", "doi": "10.48550/arXiv.2403.15217", "title": "x"},
        {"paper_id": "s2_c", "title": "A Traveling-Wave Amplifier Study"},
        {"paper_id": "arxiv_2403.15217v2", "title": "x"},
    ]
    new = {"paper_id": "s2_d", "title": "A different paper altogether, really"}
    assert downloader._dedup(copies + [new, dict(new)]) == [new]


def test_short_titles_do_not_identify_a_paper():
    assert not identity_keys({"title": "Quantum radar"})
