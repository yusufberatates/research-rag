"""Registry of what is already in the corpus, for download-time dedup.

Builds the set of known paper identities by scanning the per-topic
``raw/*.meta.json`` sidecars and ``extracted/*.json`` records, so the
downloader can skip anything already fetched (even under a different topic or
reached via a different query / snowball path).
"""
from __future__ import annotations

import json

from research_rag.library import active
from research_rag.paper_ids import identity_keys


def known_keys() -> set[str]:
    """Identity keys (see research_rag.paper_ids) of every paper in the active
    library."""
    keys: set[str] = set()
    papers_dir = active().papers_dir
    if not papers_dir.exists():
        return keys

    for meta_path in papers_dir.glob("*/raw/*.meta.json"):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        keys |= identity_keys(meta)

    for ex_path in papers_dir.glob("*/extracted/*.json"):
        try:
            rec = json.loads(ex_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        keys |= identity_keys(rec)

    return keys
