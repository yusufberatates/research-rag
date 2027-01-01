"""Paper identity: internal ids, public URLs, and "is this the same paper?".

Internal ids are ``arxiv_<id>`` and ``s2_<paperId>``. They double as file
names, so the slash in pre-2007 arXiv ids is stored as an underscore:
``quant-ph/0201114v1`` -> ``arxiv_quant-ph_0201114v1``.
"""
from __future__ import annotations

import re
from urllib.parse import urlparse

_VERSION = re.compile(r"v\d+$")
_OLD_STYLE = re.compile(r"^([a-z-]+(?:\.[A-Za-z-]+)?)_(\d{7})$")
_ARXIV_DOI = "10.48550/arxiv."
# Below this many characters a title ("Quantum radar") may legitimately be
# shared by different papers, so it is not used as an identity.
_MIN_TITLE_KEY_CHARS = 25


def normalize_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    doi = doi.strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if doi.startswith(prefix):
            doi = doi[len(prefix):]
    return doi or None


def make_arxiv_paper_id(arxiv_id: str) -> str:
    """``quant-ph/0201114v1`` -> ``arxiv_quant-ph_0201114v1``."""
    return "arxiv_" + arxiv_id.replace("/", "_")


def arxiv_id_from_url(url: str | None) -> str | None:
    """Versionless arXiv id from an arxiv.org abs/pdf URL, else None."""
    parsed = urlparse(url or "")
    host = (parsed.hostname or "").lower()
    if host != "arxiv.org" and not host.endswith(".arxiv.org"):
        return None
    m = re.match(r"^/(?:abs|pdf)/(.+?)(?:\.pdf)?/?$", parsed.path)
    return _VERSION.sub("", m.group(1)) if m else None


def arxiv_id_from_paper_id(paper_id: str) -> str | None:
    """Versionless arXiv id from an internal id, or None if it is not an arXiv
    id or is an old-style number stored without its archive (which arXiv
    cannot resolve)."""
    if not paper_id.startswith("arxiv_"):
        return None
    base = _VERSION.sub("", paper_id[len("arxiv_"):])
    m = _OLD_STYLE.match(base)
    if m:
        return f"{m.group(1)}/{m.group(2)}"
    if re.fullmatch(r"\d{7}", base):
        return None
    return base


def title_key(title: str | None) -> str | None:
    key = re.sub(r"[^a-z0-9]+", "", (title or "").lower())
    return key if len(key) >= _MIN_TITLE_KEY_CHARS else None


def identity_keys(paper: dict) -> set[str]:
    """Every key under which ``paper`` can be recognised. Two papers sharing
    any key are the same work, e.g. an arXiv preprint and the Semantic Scholar
    entry whose open-access PDF is that preprint."""
    keys: set[str] = set()
    pid = paper.get("paper_id") or ""
    if pid:
        keys.add(f"id:{pid}")
    doi = normalize_doi(paper.get("doi"))
    arxiv = arxiv_id_from_paper_id(pid) or arxiv_id_from_url(paper.get("pdf_url"))
    if doi and doi.startswith(_ARXIV_DOI):
        arxiv = arxiv or doi[len(_ARXIV_DOI):]
    elif doi:
        keys.add(f"doi:{doi}")
    if arxiv:
        keys.add(f"arxiv:{arxiv.lower()}")
    title = title_key(paper.get("title"))
    if title:
        keys.add(f"title:{title}")
    return keys
