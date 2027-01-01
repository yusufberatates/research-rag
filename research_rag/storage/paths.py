"""Filesystem layout helpers.

Papers are organized per library (see research_rag.library) as::

    <library papers_dir>/<topic_slug>/raw/<paper_id>.pdf
    <library papers_dir>/<topic_slug>/extracted/<paper_id>.json

The quantum_radar library's papers_dir is the legacy ``data/papers``.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from research_rag.library import active


def write_json(path: Path, data) -> None:
    """Write JSON atomically, so a crash or Ctrl+C mid-write can never leave a
    truncated record or taxonomy behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


# Windows limits a path to 260 characters by default, other systems a name to 255.
_MAX_SLUG_CHARS = 100


def topic_slug(topic: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", topic.lower()).strip("_")[:_MAX_SLUG_CHARS].rstrip("_")
    return slug or "untitled_topic"


def raw_dir(topic: str) -> Path:
    d = active().papers_dir / topic_slug(topic) / "raw"
    d.mkdir(parents=True, exist_ok=True)
    return d


def extracted_dir(topic: str) -> Path:
    d = active().papers_dir / topic_slug(topic) / "extracted"
    d.mkdir(parents=True, exist_ok=True)
    return d


def raw_pdf_path(topic: str, paper_id: str) -> Path:
    safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", paper_id)
    return raw_dir(topic) / f"{safe_id}.pdf"


def extracted_json_path(topic: str, paper_id: str) -> Path:
    safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", paper_id)
    return extracted_dir(topic) / f"{safe_id}.json"


def all_extracted_json_paths() -> list[Path]:
    """Every extracted record across all topics of the active library."""
    papers_dir = active().papers_dir
    if not papers_dir.exists():
        return []
    return sorted(papers_dir.glob("*/extracted/*.json"))
