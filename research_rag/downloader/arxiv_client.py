"""Thin client for the arXiv API (https://export.arxiv.org/api/query).

Only ever talks to export.arxiv.org / arxiv.org, both on the domain
whitelist. Returns plain dataclasses describing each paper; downloading
the PDF bytes is handled separately in downloader.py so the security
checks live in one place.
"""
from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import requests

from research_rag.paper_ids import make_arxiv_paper_id
from research_rag.security import guarded_get

from .rate_limit import arxiv_api_limiter

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"
_MAX_RETRIES = 4
_BACKOFF_BASE_SECONDS = 5.0


@dataclass
class ArxivPaper:
    paper_id: str
    title: str
    authors: list[str]
    abstract: str
    year: int | None
    pdf_url: str
    doi: str | None = None
    source: str = "arxiv"


def build_search_query(
    query: str, categories: list[str] | None = None, operator: str = "AND"
) -> str:
    """arXiv search expression, optionally restricted to subject categories,
    e.g. ``(cat:physics.optics) AND (all:freeform AND all:lens)``.

    The operator is always written out: arXiv joins bare words with OR, so
    ``all:freeform lens`` matches every paper that mentions a lens."""
    words = re.findall(r"[\w.]+", query) or [query]
    text = "(" + f" {operator} ".join(f"all:{w}" for w in words) + ")"
    if not categories:
        return text
    cats = " OR ".join(f"cat:{c}" for c in categories)
    return f"({cats}) AND {text}"


def search(query: str, max_results: int = 20, categories: list[str] | None = None) -> list[ArxivPaper]:
    """Papers matching every word of ``query``, topped up with papers matching
    any of them when there are fewer than ``max_results``."""
    papers = _run_search(build_search_query(query, categories), max_results)
    if len(papers) < max_results and len(query.split()) > 1:
        have = {p.paper_id for p in papers}
        broad = _run_search(build_search_query(query, categories, "OR"), max_results)
        papers += [p for p in broad if p.paper_id not in have]
    return papers[:max_results]


def _run_search(search_query: str, max_results: int) -> list[ArxivPaper]:
    params = {
        "search_query": search_query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    # arXiv answers 429/503 when it throttles an IP; back off instead of
    # silently losing the whole search.
    for attempt in range(_MAX_RETRIES + 1):
        arxiv_api_limiter.acquire()
        resp = guarded_get(ARXIV_API_URL, params=params, timeout=30)
        if resp.status_code not in (429, 503) or attempt == _MAX_RETRIES:
            break
        delay = _BACKOFF_BASE_SECONDS * (2 ** attempt)
        print(f"arXiv returned {resp.status_code}; retrying in {delay:.0f}s "
              f"(attempt {attempt + 1}/{_MAX_RETRIES}).")
        time.sleep(delay)
    resp.raise_for_status()

    root = ET.fromstring(resp.content)
    papers: list[ArxivPaper] = []
    for entry in root.findall(f"{ATOM_NS}entry"):
        arxiv_id_full = entry.findtext(f"{ATOM_NS}id", default="")
        if "/abs/" not in arxiv_id_full:
            continue  # arXiv reports a rejected query as an <entry> too
        # Keep everything after /abs/: pre-2007 ids contain a slash
        # ("quant-ph/0201114v1") and do not resolve without the archive name.
        arxiv_id = arxiv_id_full.split("/abs/", 1)[1]
        title = (entry.findtext(f"{ATOM_NS}title", default="") or "").strip().replace("\n", " ")
        abstract = (entry.findtext(f"{ATOM_NS}summary", default="") or "").strip().replace("\n", " ")
        published = entry.findtext(f"{ATOM_NS}published", default="")
        year = int(published[:4]) if published[:4].isdigit() else None

        authors = [
            (a.findtext(f"{ATOM_NS}name", default="") or "").strip()
            for a in entry.findall(f"{ATOM_NS}author")
        ]

        pdf_url = ""
        for link in entry.findall(f"{ATOM_NS}link"):
            if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                pdf_url = link.attrib.get("href", "")
                break
        if not pdf_url and arxiv_id:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

        if not pdf_url:
            continue

        doi = entry.findtext(f"{ARXIV_NS}doi") or None

        papers.append(
            ArxivPaper(
                paper_id=make_arxiv_paper_id(arxiv_id),
                title=title,
                authors=authors,
                abstract=abstract,
                year=year,
                pdf_url=pdf_url,
                doi=doi,
            )
        )
    return papers
