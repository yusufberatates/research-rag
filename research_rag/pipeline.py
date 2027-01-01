"""Per-topic pipeline stages, shared by the CLI and the web UI.

Each stage works on the *active* library (see research_rag.library), reports
through an ``on_progress(stage, done, total, message)`` callback (default:
print the message, which is what the CLI shows), and checks an optional
``cancel`` event between papers so a UI "Stop" never cuts a paper in half.
Every stage is resumable: already-extracted / classified / indexed papers
are skipped on a re-run.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Callable

from research_rag.classifier import (
    attach_existing,
    classify_paper,
    consolidate_taxonomy,
    node_paths,
    paper_paths,
    summarize_paper,
)
from research_rag.downloader import download_topic
from research_rag.extractor import extract_paper
from research_rag.indexing import add_paper_to_index, indexed_paths, retag_paper
from research_rag.library import active
from research_rag.storage import (
    all_extracted_json_paths,
    extracted_dir,
    extracted_json_path,
    raw_dir,
    write_json,
)

Progress = Callable[[str, int, int, str], None]


def print_progress(stage: str, done: int, total: int, message: str) -> None:
    if message:
        print(message)


def _cancelled(cancel: threading.Event | None) -> bool:
    return cancel is not None and cancel.is_set()


def iter_raw_pdfs(topic: str) -> list[Path]:
    return sorted(raw_dir(topic).glob("*.pdf"))


def iter_extracted_records(topic: str) -> list[dict]:
    records = []
    for p in sorted(extracted_dir(topic).glob("*.json")):
        records.append(json.loads(p.read_text(encoding="utf-8")))
    return records


# --------------------------------------------------------------------------- #
# Stages
# --------------------------------------------------------------------------- #
def download_stage(
    topic: str,
    query: str | None = None,
    max_results: int = 10,
    tier: int | None = None,
    gate: bool = False,
    on_progress: Progress = print_progress,
    cancel: threading.Event | None = None,
) -> list[dict]:
    on_progress("download", 0, 1, f"Searching for '{query or topic}'...")
    results = download_topic(
        topic,
        query=query,
        max_results=max_results,
        tier=tier,
        relevance_gate=gate,
        arxiv_categories=active().arxiv_categories or None,
        should_stop=cancel.is_set if cancel is not None else None,
    )
    on_progress("download", 1, 1, f"Downloaded {len(results)} papers for topic '{topic}'.")
    for r in results:
        on_progress("download", 1, 1, f"  - {r['title']} [{r['source']}]")
    return results


def extract_topic(
    topic: str,
    on_progress: Progress = print_progress,
    cancel: threading.Event | None = None,
) -> int:
    pdfs = iter_raw_pdfs(topic)
    if not pdfs:
        on_progress("extract", 0, 0, f"No raw PDFs found for topic '{topic}'. Run 'download' first.")
        return 0
    done = 0
    for i, pdf_path in enumerate(pdfs, 1):
        if _cancelled(cancel):
            break
        # Resumable. The record also holds the paper's summary and taxonomy path,
        # so extracting again would erase its classification.
        if extracted_json_path(topic, pdf_path.stem).exists():
            on_progress("extract", i, len(pdfs), f"Already extracted: {pdf_path.stem} (skip)")
            continue
        try:
            record = extract_paper(pdf_path, topic, pdf_path.stem)
        except Exception as exc:  # one damaged PDF must not stop the topic
            on_progress(
                "extract", i, len(pdfs),
                f"Could not read {pdf_path.name}, skipping ({type(exc).__name__}: {exc})",
            )
            continue
        done += 1
        on_progress(
            "extract", i, len(pdfs),
            f"Extracted: {record['title']} ({record['num_pages']} pages, ocr={record['ocr_used']})",
        )
    return done


def classify_topic(
    topic: str,
    on_progress: Progress = print_progress,
    cancel: threading.Event | None = None,
) -> int:
    records = iter_extracted_records(topic)
    if not records:
        on_progress("classify", 0, 0, f"No extracted papers found for topic '{topic}'. Run 'extract' first.")
        return 0
    done = 0
    for i, record in enumerate(records, 1):
        if _cancelled(cancel):
            break
        # Resumable: skip papers already classified (so a re-run continues).
        # Still re-attach to the taxonomy tree, which may be out of sync with
        # the record (e.g. after reset_taxonomy) -- cheap no-op when present.
        if record.get("field") and record.get("tier") is not None:
            reattached = attach_existing(record)
            note = " (re-attached to taxonomy)" if reattached else ""
            on_progress("classify", i, len(records), f"Already classified: {record['title']} (skip){note}")
            continue
        summary = summarize_paper(record)
        result = classify_paper(record, summary)
        record["summary"] = summary
        record["field"] = result["field"]
        record["subfield"] = result["subfield"]
        record["subsubfield"] = result["subsubfield"]
        # An explicit tier set at download time wins; otherwise derive from field.
        if record.get("tier") is None:
            record["tier"] = result["tier"]
        out_path = extracted_dir(topic) / f"{record['paper_id']}.json"
        write_json(out_path, record)
        done += 1
        on_progress(
            "classify", i, len(records),
            f"Classified: {record['title']} -> "
            f"{result['field']} / {result['subfield']} / {result['subsubfield']} "
            f"(tier {record['tier']})",
        )
    return done


def index_topic(
    topic: str,
    on_progress: Progress = print_progress,
    cancel: threading.Event | None = None,
) -> int:
    records = iter_extracted_records(topic)
    if not records:
        on_progress("index", 0, 0, f"No extracted papers found for topic '{topic}'. Run 'extract'/'classify' first.")
        return 0
    # Resumable: skip papers already embedded (so a re-run continues).
    already_indexed = indexed_paths()
    skipped = done = 0
    for i, record in enumerate(records, 1):
        if _cancelled(cancel):
            break
        # Never invent a field for an unclassified record. A silent fallback to
        # supporting_quantum_optics/uncategorized tags chunks with a path that
        # exists in NO taxonomy node, so the hierarchical router can never
        # retrieve the paper -- it looks "indexed" but is invisible to queries.
        # Skip it loudly so classification failures surface instead of hiding.
        field = record.get("field")
        if not field:
            skipped += 1
            on_progress("index", i, len(records), f"Not classified, skipping (run 'classify' first): {record['title']}")
            continue
        subfield = record.get("subfield") or "uncategorized"
        subsubfield = record.get("subsubfield") or "uncategorized"
        if record["paper_id"] in already_indexed:
            # Chunks filed under an old path are invisible to routed queries.
            note = ""
            if already_indexed[record["paper_id"]] != {(field, subfield, subsubfield)}:
                retag_paper(record, field, subfield, subsubfield)
                note = " (moved to its current path)"
            on_progress("index", i, len(records), f"Already indexed: {record['title']} (skip){note}")
            continue
        add_paper_to_index(record, field, subfield, subsubfield)
        done += 1
        on_progress("index", i, len(records), f"Indexed: {record['title']} ({field} / {subfield} / {subsubfield})")
    if skipped:
        on_progress(
            "index", len(records), len(records),
            f"Skipped {skipped} unclassified paper(s). Run "
            f"'classify {topic}', then re-run 'index {topic}'.",
        )
    return done


def sync_with_records(on_progress: Progress = print_progress) -> dict:
    """Make the taxonomy tree and the vector index agree with the extracted
    records, which hold each paper's authoritative path: attach missing papers,
    remove a paper from any other leaf, and re-tag chunks filed under an old
    path. Nothing is downloaded, re-read or embedded."""
    in_index = indexed_paths()
    seen = tree_fixed = index_fixed = 0
    for json_path in all_extracted_json_paths():
        try:
            record = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not record.get("field"):
            continue
        seen += 1
        title = record.get("title", record.get("paper_id"))
        if attach_existing(record):
            tree_fixed += 1
            on_progress("sync", seen, 0, f"  tree:  {title}")
        path = (
            record["field"],
            record.get("subfield") or "uncategorized",
            record.get("subsubfield") or "uncategorized",
        )
        if in_index.get(record["paper_id"], {path}) != {path}:
            retag_paper(record, *path)
            index_fixed += 1
            on_progress("sync", seen, 0, f"  index: {title}")
    return {"papers": seen, "tree_fixed": tree_fixed, "index_fixed": index_fixed}


def consolidate_and_retag(
    on_progress: Progress = print_progress, known: set[tuple[str, ...]] | None = None,
) -> dict:
    """Merge redundant sibling nodes, then re-tag papers whose path changed,
    both in their extracted records and in the vector index. ``known`` limits
    the merge to newer nodes, see ``consolidate_taxonomy``."""
    result = consolidate_taxonomy(known)
    on_progress("consolidate", 0, 1, "Consolidated taxonomy.")
    on_progress("consolidate", 0, 1, f"  before: {result['before']}")
    on_progress("consolidate", 0, 1, f"  after:  {result['after']}")

    paths = paper_paths()
    retagged = 0
    for json_path in all_extracted_json_paths():
        record = json.loads(json_path.read_text(encoding="utf-8"))
        pid = record.get("paper_id")
        if pid not in paths:
            continue
        field, subfield, subsubfield = paths[pid]
        current = (record.get("field"), record.get("subfield"), record.get("subsubfield"))
        if current == (field, subfield, subsubfield):
            continue
        record["field"], record["subfield"], record["subsubfield"] = (
            field,
            subfield,
            subsubfield,
        )
        write_json(json_path, record)
        if not retag_paper(record, field, subfield, subsubfield):
            add_paper_to_index(record, field, subfield, subsubfield)
        retagged += 1
        on_progress(
            "consolidate", 0, 1,
            f"  re-tagged: {record.get('title', pid)} -> {field} / {subfield} / {subsubfield}",
        )
    on_progress("consolidate", 1, 1, f"Re-tagged {retagged} paper(s).")
    result["retagged"] = retagged
    return result


# --------------------------------------------------------------------------- #
# Whole fetch job (used by the UI "Fetch papers" button)
# --------------------------------------------------------------------------- #
def run_fetch(
    queries: list[str],
    max_results: int = 5,
    gate: bool = True,
    on_progress: Progress = print_progress,
    cancel: threading.Event | None = None,
) -> dict:
    """Download -> extract -> classify -> index each query in turn for the
    active library, then consolidate. Each query is finished completely before
    the next starts, so a Stop keeps everything already processed searchable.
    """
    from research_rag.downloader.semantic_scholar_client import reset_s2_search_status
    from research_rag.query import reset_bm25, reset_router_cache

    # An outage during an earlier fetch must not switch the source off for good.
    reset_s2_search_status()
    totals = {"downloaded": 0, "classified": 0, "indexed": 0, "queries_done": 0}
    known = node_paths()
    n = len(queries)
    for qi, query in enumerate(queries, 1):
        if _cancelled(cancel):
            break
        on_progress("query", qi - 1, n, f"=== [{qi}/{n}] {query} ===")
        topic = query
        totals["downloaded"] += len(download_stage(
            topic, query, max_results, gate=gate, on_progress=on_progress, cancel=cancel
        ))
        extract_topic(topic, on_progress, cancel)
        totals["classified"] += classify_topic(topic, on_progress, cancel)
        totals["indexed"] += index_topic(topic, on_progress, cancel)
        if not _cancelled(cancel):
            totals["queries_done"] += 1
            on_progress("query", qi, n, f"Finished '{query}'.")

    if totals["indexed"] and not _cancelled(cancel):
        on_progress("consolidate", 0, 1, "=== Checking new topics for duplicates ===")
        consolidate_and_retag(on_progress, known)

    # New papers must be visible to the next question in this process.
    reset_bm25()
    reset_router_cache()
    totals["cancelled"] = _cancelled(cancel)
    return totals
