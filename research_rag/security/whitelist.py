"""Domain whitelist enforcement.

Every outbound HTTP request made by the downloader must pass through
``assert_domain_allowed`` first. This is the single choke point that keeps
the system from ever fetching content from an untrusted host.
"""
from __future__ import annotations

from urllib3.exceptions import LocationParseError
from urllib3.util import parse_url

from research_rag.config import ALLOWED_DOMAINS


class DomainNotAllowedError(Exception):
    """Raised when a URL's host is not on the whitelist."""


def url_host(url: str) -> str:
    """Host that ``requests`` would contact for ``url``, or "" if there is none.

    Uses the parser that requests itself uses. urllib.parse reads
    ``https://evil.example\\@arxiv.org/`` as arxiv.org, requests goes to
    evil.example."""
    try:
        parts = parse_url(url)
    except LocationParseError:
        return ""
    return (parts.host or "").lower() if parts.scheme in ("http", "https") else ""


def is_domain_allowed(url: str) -> bool:
    host = url_host(url)
    if not host:
        return False
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def assert_domain_allowed(url: str) -> None:
    if not is_domain_allowed(url):
        raise DomainNotAllowedError(
            f"Refusing to contact non-whitelisted host for URL: {url}"
        )
