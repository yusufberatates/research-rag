"""Thin client for the Semantic Scholar Graph API.

Papers returned by Semantic Scholar often link to open-access PDFs hosted
on third-party domains (publisher sites, institutional repos, etc.). Since
the downloader only trusts arxiv.org / semanticscholar.org / pubmed, any
result whose PDF URL is not on the whitelist is dropped rather than
silently fetched.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import requests

from research_rag.config import (
    S2_BACKOFF_BASE_SECONDS,
    S2_BACKOFF_ENABLED,
    S2_BACKOFF_MAX_SECONDS,
    S2_MAX_RETRIES,
    SEMANTIC_SCHOLAR_API_KEY,
    SEMANTIC_SCHOLAR_REQUEST_DELAY_SECONDS,
)
from research_rag.paper_ids import arxiv_id_from_paper_id
from research_rag.security import guarded_get, is_domain_allowed

from .rate_limit import s2_limiter

SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
PAPER_URL = "https://api.semanticscholar.org/graph/v1/paper"
FIELDS = "title,abstract,year,authors,openAccessPdf,externalIds"

# Status codes worth retrying with backoff (rate limit + transient server errors).
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}

# Session-level flag: set after the search endpoint exhausts all retries so
# subsequent pipeline topics don't burn another ~60 s waiting on a clearly-down
# endpoint. Resets automatically on a fresh process; call
# reset_s2_search_status() to retry within a long-running session.
_s2_search_down = False

# The /paper/search endpoint is throttled far more aggressively than /references
# or /paper/{id}, so cap its retries at 3 (saves ~60 s when the endpoint is down
# for the session) while leaving refs/paper at S2_MAX_RETRIES.
_SEARCH_MAX_RETRIES = min(S2_MAX_RETRIES, 3)
_SEARCH_MAX_RESULTS = 100  # the API refuses a larger limit


def reset_s2_search_status() -> None:
    """Clear the session-down flag so search is retried (e.g. after a wait)."""
    global _s2_search_down
    _s2_search_down = False


def _headers() -> dict:
    """Authenticated header when an API key is configured, else keyless."""
    return {"x-api-key": SEMANTIC_SCHOLAR_API_KEY} if SEMANTIC_SCHOLAR_API_KEY else {}


def _get_with_backoff(
    url: str, params: dict, timeout: int = 30, max_retries: int | None = None
) -> requests.Response:
    """GET with optional exponential backoff on 429/5xx.

    When ``S2_BACKOFF_ENABLED`` is off, behaves like a plain single request
    (raising for status), preserving the previous fail-fast behaviour.
    ``max_retries`` overrides ``S2_MAX_RETRIES`` for callers that need a
    shorter retry budget (e.g. the search endpoint).
    """
    attempts = (max_retries if max_retries is not None else S2_MAX_RETRIES) if S2_BACKOFF_ENABLED else 0
    for attempt in range(attempts + 1):
        s2_limiter.acquire()
        resp = guarded_get(url, params=params, timeout=timeout, headers=_headers())
        if resp.status_code not in _RETRYABLE_STATUS or attempt == attempts:
            resp.raise_for_status()
            return resp
        # Honour a Retry-After header if present, else exponential backoff.
        retry_after = resp.headers.get("Retry-After")
        if retry_after and retry_after.isdigit():
            delay = float(retry_after)
        else:
            delay = S2_BACKOFF_BASE_SECONDS * (2 ** attempt)
        delay = min(delay, S2_BACKOFF_MAX_SECONDS)
        # Tag each retry with auth status so a 429 storm is never ambiguous:
        # [keyed] storms = S2 throttling this endpoint (the /paper/search
        # endpoint does this even with a valid key); [KEYLESS] storms = the key
        # isn't loaded in this process. Endpoint helps tell search from refs.
        auth = "keyed" if SEMANTIC_SCHOLAR_API_KEY else "KEYLESS"
        endpoint = "search" if "/search" in url else ("refs" if "/references" in url else "paper")
        print(
            f"Semantic Scholar returned {resp.status_code} [{auth}/{endpoint}]; "
            f"retrying in {delay:.0f}s (attempt {attempt + 1}/{attempts})."
        )
        time.sleep(delay)
    # Unreachable, but keeps type checkers happy.
    raise RuntimeError("unreachable")


@dataclass
class SemanticScholarPaper:
    paper_id: str
    title: str
    authors: list[str]
    abstract: str
    year: int | None
    pdf_url: str
    doi: str | None = None
    source: str = "semanticscholar"


def _paper_from_item(item: dict) -> SemanticScholarPaper | None:
    """Build a SemanticScholarPaper from a Graph API paper object, or None if
    it has no id or no open-access PDF on a whitelisted domain."""
    if not item or not item.get("paperId"):
        return None
    oa = item.get("openAccessPdf") or {}
    pdf_url = oa.get("url") or ""
    if not pdf_url or not is_domain_allowed(pdf_url):
        return None
    external = item.get("externalIds") or {}
    authors = [a["name"] for a in item.get("authors") or [] if a.get("name")]
    return SemanticScholarPaper(
        paper_id=f"s2_{item['paperId']}",
        title=(item.get("title") or "").strip(),
        authors=authors,
        abstract=(item.get("abstract") or "").strip(),
        year=item.get("year"),
        pdf_url=pdf_url,
        doi=(external.get("DOI") or external.get("doi")),
    )


def search(query: str, max_results: int = 20) -> list[SemanticScholarPaper]:
    global _s2_search_down
    if _s2_search_down:
        print("S2 search skipped (endpoint was down earlier this session; arXiv-only mode).")
        return []
    params = {"query": query, "limit": min(max_results, _SEARCH_MAX_RESULTS), "fields": FIELDS}
    try:
        resp = _get_with_backoff(SEARCH_URL, params=params, timeout=30, max_retries=_SEARCH_MAX_RETRIES)
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status is not None and status not in _RETRYABLE_STATUS:
            # This request was refused; the next one may be fine.
            print(f"S2 search failed ({status}) for '{query}'; continuing without it.")
            return []
        _s2_search_down = True
        print(
            f"S2 search failed ({status or '?'}) "
            "after all retries — switching to arXiv-only mode for this session. "
            "Call reset_s2_search_status() or restart to retry."
        )
        return []
    time.sleep(SEMANTIC_SCHOLAR_REQUEST_DELAY_SECONDS)

    data = resp.json()
    papers: list[SemanticScholarPaper] = []
    for item in data.get("data") or []:
        paper = _paper_from_item(item)
        if paper is not None:
            papers.append(paper)
    return papers


def get_references(paper_ref: str, limit: int = 50) -> list[SemanticScholarPaper]:
    """Return the papers cited by ``paper_ref`` (its reference list).

    ``paper_ref`` may be an arXiv id formatted as ``ARXIV:2407.21701`` or a
    Semantic Scholar paper id. Only references with an open-access PDF on a
    whitelisted domain are returned; the rest are dropped (snowball can only
    ingest what it is allowed to fetch).

    A paper Semantic Scholar does not know (400/404) has no references. Any other
    failure is raised: "could not ask" must not pass for "cites nothing".
    """
    url = f"{PAPER_URL}/{paper_ref}/references"
    params = {"fields": FIELDS, "limit": limit}
    try:
        resp = _get_with_backoff(url, params=params, timeout=30)
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code in (400, 404):
            return []
        raise
    time.sleep(SEMANTIC_SCHOLAR_REQUEST_DELAY_SECONDS)

    out: list[SemanticScholarPaper] = []
    for row in resp.json().get("data") or []:  # null for some papers
        paper = _paper_from_item(row.get("citedPaper") or {})
        if paper is not None:
            out.append(paper)
    return out


def paper_ref(paper_id: str) -> str | None:
    """Convert any internal paper_id into a Semantic Scholar Graph API paper
    reference usable in ``/paper/{ref}/references``, or None if its id type
    cannot be resolved.

    The Graph API accepts several id forms; we map our two internal prefixes:

      * ``arxiv_<id>``   -> ``ARXIV:<id>``   (trailing version suffix stripped)
      * ``s2_<paperId>`` -> ``<paperId>``    (the raw Semantic Scholar paperId,
                                              which the API takes directly)

    Without the ``s2_`` case, every Semantic-Scholar-sourced paper -- which
    includes basically everything snowball itself discovers -- is a dead end
    for further citation expansion. Any other id shape returns None so the
    caller can log and skip it rather than fetch the wrong reference list.
    """
    arxiv_id = arxiv_id_from_paper_id(paper_id)
    if arxiv_id:
        return f"ARXIV:{arxiv_id}"
    if paper_id.startswith("s2_"):
        return paper_id[len("s2_"):].strip() or None
    return None
