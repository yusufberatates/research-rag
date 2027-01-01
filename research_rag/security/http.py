"""The only way this project fetches anything from the internet.

``requests`` follows redirects on its own, so checking just the first URL
would let a whitelisted host forward the download to any other host. Here
every hop is checked before it is contacted.
"""
from __future__ import annotations

from urllib.parse import urljoin, urlparse

import requests

from .whitelist import assert_domain_allowed

_MAX_REDIRECTS = 5


def guarded_get(url: str, **kwargs) -> requests.Response:
    """``requests.get`` restricted to whitelisted hosts, redirects included.

    Raises DomainNotAllowedError if the URL or any redirect target is not
    whitelisted. The caller closes the response when streaming."""
    headers = dict(kwargs.pop("headers", None) or {})
    params = kwargs.pop("params", None)
    for _ in range(_MAX_REDIRECTS + 1):
        assert_domain_allowed(url)
        resp = requests.get(url, params=params, headers=headers, allow_redirects=False, **kwargs)
        if not resp.is_redirect:
            return resp
        target = urljoin(resp.url or url, resp.headers["location"])
        resp.close()
        if urlparse(target).hostname != urlparse(url).hostname:
            headers.pop("x-api-key", None)  # never hand the S2 key to another host
        url, params = target, None  # the redirect target carries its own query
    raise requests.TooManyRedirects(f"More than {_MAX_REDIRECTS} redirects for {url}")
