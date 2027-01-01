"""Command-line interface tying every component together.

Subcommands:
  download <topic> [--query Q] [--max-results N]
  extract  <topic>
  classify <topic>
  index    <topic>
  pipeline <topic> [--query Q] [--max-results N]   (download+extract+classify+index)
  query    "<question>"
  chat                              interactive multi-turn query session
  taxonomy                          show the current field tree
  consolidate_taxonomy              merge semantically similar sibling nodes
  reset_taxonomy                    overwrite taxonomy with the seeded 7 fields
  rebuild_taxonomy                  make tree and index agree with the classified records
  reclassify                        re-run classification over the whole corpus
  reset_index                       drop the local vector store collection
  libraries                         list libraries (separate per-domain corpora)
  new_library --preset P            create a library from a preset (optics, condensed_matter)
  ui                                open the web interface

Every command acts on one library: --library <slug> (default quantum_radar).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from research_rag.classifier import (
    classify_paper,
    load_taxonomy,
    node_paths,
    reset_to_seed,
    summarize_paper,
)
from research_rag.indexing import add_paper_to_index, retag_paper
from research_rag.ingest import NightlyController, snowball
from research_rag.library import (
    DEFAULT_LIBRARY,
    active,
    library_slugs,
    list_libraries,
    paper_count,
    set_active,
)
from research_rag.pipeline import (
    classify_topic,
    consolidate_and_retag,
    download_stage,
    extract_topic,
    index_topic,
    sync_with_records,
)
from research_rag.llm import OllamaUnavailable, ensure_available
from research_rag.query import answer_question
from research_rag.storage import all_extracted_json_paths, write_json


def cmd_download(args: argparse.Namespace) -> None:
    download_stage(
        args.topic,
        query=args.query,
        max_results=args.max_results,
        tier=getattr(args, "tier", None),
        gate=getattr(args, "gate", False),
    )


def cmd_extract(args: argparse.Namespace) -> None:
    extract_topic(args.topic)


def cmd_classify(args: argparse.Namespace) -> None:
    classify_topic(args.topic)


def cmd_index(args: argparse.Namespace) -> None:
    index_topic(args.topic)


def cmd_pipeline(args: argparse.Namespace) -> None:
    known = node_paths()
    cmd_download(args)
    cmd_extract(args)
    cmd_classify(args)
    cmd_index(args)
    print("\n=== Checking new topics for duplicates ===")
    # Also re-tags records and index chunks: a merge changes papers' paths.
    result = consolidate_and_retag(on_progress=lambda *_: None, known=known)
    b = result.get("before", {})
    a = result.get("after",  {})
    delta_ss = b.get("subsubfields", 0) - a.get("subsubfields", 0)
    delta_s  = b.get("subfields",    0) - a.get("subfields",    0)
    if delta_ss or delta_s:
        print(f"  Merged {delta_s} subfield(s), {delta_ss} sub-subfield(s) "
              f"({b['subsubfields']} → {a['subsubfields']} leaves)")
    else:
        print("  No redundant nodes found.")


def _print_result(result: dict) -> None:
    print("\n=== Answer ===")
    print(result["answer"])
    print(f"\n(routing: {result['routing']})")
    print("\n=== Citations ===")
    if not result["citations"]:
        print("(no sources retrieved)")
    for c in result["citations"]:  # numbered to match the [N] markers in the answer
        path = " / ".join(
            x for x in (c.get("field"), c.get("subfield"), c.get("subsubfield")) if x
        )
        url_part = f"\n      {c['url']}" if c.get("url") else ""
        print(f"  [{c['number']}] {c['title']} — {c['authors']} ({c['year'] or 'n.d.'})  ({path}){url_part}")


def cmd_query(args: argparse.Namespace) -> None:
    _print_result(answer_question(args.question))


def cmd_chat(args: argparse.Namespace) -> None:
    """Interactive multi-turn query session. Follow-up questions are condensed
    against prior turns so pronoun references and context carry across turns."""
    print("Research RAG — chat mode  (type 'exit' or press Ctrl+C to quit)")
    print("Each follow-up question is automatically resolved against prior context.\n")
    history: list[tuple[str, str]] = []
    while True:
        try:
            question = input("Q: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting chat.")
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            break
        result = answer_question(question, history=history if history else None)
        print(f"\nA: {result['answer']}")
        print(f"   (routing: {result['routing']})")
        if result["citations"]:
            print("   Sources:")
            for c in result["citations"]:
                url_part = f"  <{c['url']}>" if c.get("url") else ""
                print(f"     [{c['number']}] {c['title']} ({c['year'] or 'n.d.'}){url_part}")
        print()
        history.append((question, result["answer"]))


def cmd_taxonomy(args: argparse.Namespace) -> None:
    taxonomy = load_taxonomy()
    fields = taxonomy.get("fields", {})
    if not fields:
        print("(taxonomy is empty)")
        return
    for field, fdata in fields.items():
        subs = fdata.get("subfields", {})
        n_papers = sum(
            len(ss.get("paper_ids", []))
            for s in subs.values()
            for ss in s.get("subsubfields", {}).values()
        )
        marker = "" if n_papers else "  (empty)"
        print(f"- {field}  [{n_papers} papers]{marker}")
        for subfield, sdata in subs.items():
            print(f"    - {subfield}")
            for subsub, ssdata in sdata.get("subsubfields", {}).items():
                pids = ssdata.get("paper_ids", [])
                print(f"        - {subsub}: {', '.join(pids) if pids else '(no papers)'}")


def cmd_consolidate(args: argparse.Namespace) -> None:
    # Merging nodes changes papers' paths, so re-tag records + index chunks too.
    consolidate_and_retag()


def cmd_libraries(args: argparse.Namespace) -> None:
    current = active().slug
    for lib in list_libraries():
        marker = "*" if lib.slug == current else " "
        cats = f"  arXiv: {', '.join(lib.arxiv_categories)}" if lib.arxiv_categories else ""
        print(f"{marker} {lib.slug}  [{paper_count(lib)} papers]  {lib.name}{cats}")
    from research_rag.library_presets import PRESETS

    missing = [k for k in PRESETS if k not in {l.slug for l in list_libraries()}]
    if missing:
        print(f"\nPresets not created yet: {', '.join(missing)}  (new_library --preset <name>)")


def cmd_new_library(args: argparse.Namespace) -> None:
    from research_rag.library_presets import create_from_preset

    lib = create_from_preset(args.preset)
    print(f"Created library '{lib.slug}' ({lib.name}) with {len(lib.seed_fields)} main fields.")
    print(f"Fetch papers: python main.py --library {lib.slug} pipeline \"<topic>\" --gate")


def cmd_ui(args: argparse.Namespace) -> None:
    import os
    import subprocess

    root = Path(__file__).resolve().parent.parent
    app = Path(__file__).resolve().parent / "ui" / "app.py"
    env = {**os.environ, "PYTHONPATH": str(root)}
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(app),
        "--server.address", "127.0.0.1",
        "--server.port", str(args.port),
        "--browser.gatherUsageStats", "false",
    ]
    print(f"Starting the research_rag UI at http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    child = subprocess.Popen(cmd, cwd=str(root), env=env)
    while True:  # on Ctrl+C let the UI close the vector store itself
        try:
            raise SystemExit(child.wait())
        except KeyboardInterrupt:
            continue


def cmd_pipeline_stats(args: argparse.Namespace) -> None:
    from research_rag.stats import print_stats

    print_stats()


def cmd_reset_taxonomy(args: argparse.Namespace) -> None:
    reset_to_seed()
    print(f"Taxonomy reset to the {len(active().seed_fields)} seeded top-level fields.")


def cmd_reclassify(args: argparse.Namespace) -> None:
    """Rebuild classifications for the whole corpus from a fresh seeded
    taxonomy, using the improved classifier.

    Overwrites each record's field/subfield/subsubfield/tier (reusing the
    stored summary, so PDFs are never re-read) and re-tags the vector index
    ONLY for papers whose path actually changed -- so unchanged papers are not
    needlessly re-embedded. Destructive to existing classifications.

    Run this alone: it writes both the taxonomy and the vector store, which
    must not be touched by a concurrent pipeline run."""
    reset_to_seed()
    print("Taxonomy reset to seed; re-classifying with the improved classifier.")
    records = []
    for json_path in all_extracted_json_paths():
        try:
            records.append((json_path, json.loads(json_path.read_text(encoding="utf-8"))))
        except (OSError, json.JSONDecodeError):
            continue
    total = len(records)
    retagged = 0
    for i, (json_path, record) in enumerate(records, 1):
        old = (record.get("field"), record.get("subfield"), record.get("subsubfield"))
        summary = record.get("summary") or summarize_paper(record)
        result = classify_paper(record, summary)
        new = (result["field"], result["subfield"], result["subsubfield"])
        record["summary"] = summary
        record["field"], record["subfield"], record["subsubfield"] = new
        record["tier"] = result["tier"]
        write_json(json_path, record)
        changed = new != old
        if changed:
            if not retag_paper(record, *new):
                add_paper_to_index(record, *new)
            retagged += 1
        print(
            f"[{i}/{total}] {' / '.join(new)}"
            f"{'  (re-tagged)' if changed else ''}  <- {record.get('title', '?')[:70]}"
        )
    print(f"Re-classified {total} record(s); re-tagged {retagged} changed paper(s).")


def cmd_rebuild_taxonomy(args: argparse.Namespace) -> None:
    """Make the taxonomy tree and the vector index agree with the classified
    records.

    Repairs a tree or index that has fallen out of sync with the corpus (e.g.
    after a reset_taxonomy while records kept their classification) without
    re-downloading, re-extracting, re-embedding or re-running the classifier."""
    r = sync_with_records()
    print(
        f"Checked {r['papers']} classified paper(s): corrected {r['tree_fixed']} in the "
        f"taxonomy tree and {r['index_fixed']} in the vector index."
    )


def cmd_snowball(args: argparse.Namespace) -> None:
    nc = NightlyController("snowball", enabled=args.nightly)
    result = snowball(
        tier=args.tier,
        max_papers=args.max_papers,
        dry_run=args.dry_run,
        refs_per_paper=args.refs,
        nightly=nc,
    )
    if result.get("interrupted"):
        print(f"Interrupted after ingesting {result['ingested']} papers.")
        return
    if args.dry_run:
        print(f"Dry run: {result['would_ingest']} paper(s) would be ingested (tier<={args.tier}).")
        for d in result["decisions"]:
            print(f"  - {d['title'][:75]} -> {d['field']} (tier {d['tier']})")
    else:
        print(f"Snowball ingested {result['ingested']} paper(s) (tier<={args.tier}).")


def cmd_healthcheck(args: argparse.Namespace) -> None:
    """Verify Ollama is reachable and the required models are present, and
    report the Semantic Scholar key status.

    Exits non-zero only on the Ollama check (the LLM is required); the S2 key is
    optional, so its status is reported but never fatal."""
    from research_rag.config import SEMANTIC_SCHOLAR_API_KEY
    from research_rag.llm.ollama_client import check_health

    ok, msg = check_health()
    print(msg)
    # Authoritative S2 key status: read via the SAME loader the downloader and
    # snowball use (env var OR data/s2_api_key.txt, BOM-tolerant, stripped), so
    # it can never contradict what actually happens at runtime.
    if SEMANTIC_SCHOLAR_API_KEY:
        print(
            f"Semantic Scholar key: detected (len {len(SEMANTIC_SCHOLAR_API_KEY)}); "
            "S2 calls will be authenticated."
        )
    else:
        print(
            "Semantic Scholar key: NOT found (checked env SEMANTIC_SCHOLAR_API_KEY "
            "and data/s2_api_key.txt); S2 will run keyless (slower, more 429s)."
        )
    if not ok:
        raise SystemExit(2)


def cmd_reset_index(args: argparse.Namespace) -> None:
    from research_rag.indexing.vector_store import get_qdrant_client

    collection = active().collection
    client = get_qdrant_client()
    existing = [c.name for c in client.get_collections().collections]
    if collection in existing:
        client.delete_collection(collection)
        print(f"Dropped vector store collection '{collection}'.")
    else:
        print("No vector store collection to drop.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="research_rag", description="Local offline research paper RAG system")
    parser.add_argument("--library", default=DEFAULT_LIBRARY,
                        help="Library (per-domain corpus) to act on; see 'libraries'")
    sub = parser.add_subparsers(dest="command", required=True)

    p_download = sub.add_parser("download", help="Search and download papers for a topic")
    p_download.add_argument("topic", help="Topic name (used as the storage folder)")
    p_download.add_argument("--query", default=None, help="Search query (defaults to topic name)")
    p_download.add_argument("--max-results", type=int, default=10)
    p_download.add_argument("--tier", type=int, choices=(1, 2, 3), default=None,
                            help="Force a tier (1 core / 2 supporting / 3 adjacent) for this batch")
    p_download.add_argument("--gate", action="store_true",
                            help="LLM relevance-gate candidates against the taxonomy before downloading")
    p_download.set_defaults(func=cmd_download)

    p_extract = sub.add_parser("extract", help="Extract text/metadata from downloaded PDFs")
    p_extract.add_argument("topic")
    p_extract.set_defaults(func=cmd_extract)

    p_classify = sub.add_parser("classify", help="Summarize and classify extracted papers")
    p_classify.add_argument("topic")
    p_classify.set_defaults(func=cmd_classify)

    p_index = sub.add_parser("index", help="Add classified papers to the vector index")
    p_index.add_argument("topic")
    p_index.set_defaults(func=cmd_index)

    p_pipeline = sub.add_parser("pipeline", help="Run download+extract+classify+index for a topic")
    p_pipeline.add_argument("topic")
    p_pipeline.add_argument("--query", default=None)
    p_pipeline.add_argument("--max-results", type=int, default=10)
    p_pipeline.add_argument("--tier", type=int, choices=(1, 2, 3), default=None,
                            help="Force a tier for this batch (default: derive from field)")
    p_pipeline.add_argument("--gate", action="store_true",
                            help="LLM relevance-gate candidates against the taxonomy before downloading")
    p_pipeline.set_defaults(func=cmd_pipeline)

    p_query = sub.add_parser("query", help="Ask a question over the indexed corpus")
    p_query.add_argument("question")
    p_query.set_defaults(func=cmd_query)

    p_chat = sub.add_parser(
        "chat", help="Interactive multi-turn query session with conversation history"
    )
    p_chat.set_defaults(func=cmd_chat)

    p_tax = sub.add_parser("taxonomy", help="Print the current field tree")
    p_tax.set_defaults(func=cmd_taxonomy)

    p_stats = sub.add_parser(
        "pipeline_stats", help="Show corpus size, disk usage, tree shape, tiers, embedding status"
    )
    p_stats.set_defaults(func=cmd_pipeline_stats)

    p_cons = sub.add_parser("consolidate_taxonomy", help="Merge semantically similar sibling nodes")
    p_cons.set_defaults(func=cmd_consolidate)

    p_rt = sub.add_parser("reset_taxonomy", help="Reset taxonomy to the 7 seeded fields")
    p_rt.set_defaults(func=cmd_reset_taxonomy)

    p_rbt = sub.add_parser(
        "rebuild_taxonomy",
        help="Make the taxonomy tree and vector index agree with the classified records",
    )
    p_rbt.set_defaults(func=cmd_rebuild_taxonomy)

    p_rc = sub.add_parser(
        "reclassify",
        help="Re-run classification over the whole corpus from a fresh taxonomy (improved classifier)",
    )
    p_rc.set_defaults(func=cmd_reclassify)

    p_ri = sub.add_parser("reset_index", help="Drop the local vector store collection")
    p_ri.set_defaults(func=cmd_reset_index)

    p_health = sub.add_parser(
        "healthcheck", help="Verify Ollama is reachable and required models are present"
    )
    p_health.set_defaults(func=cmd_healthcheck)

    p_snow = sub.add_parser(
        "snowball", help="Expand the corpus by following citations (LLM relevance-judged)"
    )
    p_snow.add_argument("--tier", type=int, choices=(1, 2, 3), default=1,
                        help="Ingest papers up to this tier (1 core / 2 +supporting / 3 +adjacent)")
    p_snow.add_argument("--max-papers", type=int, default=2000,
                        help="Stop after ingesting this many papers; 0 = unlimited "
                             "(run until the citation queue empties or you press Ctrl+C)")
    p_snow.add_argument("--refs", type=int, default=50,
                        help="References to pull per paper")
    p_snow.add_argument("--dry-run", action="store_true",
                        help="Judge relevance and report, but download/ingest nothing")
    p_snow.add_argument("--nightly", action="store_true",
                        help="Batch checkpoint, resumable, CPU-throttle 09:00-22:00, log + notify")
    p_snow.set_defaults(func=cmd_snowball)

    p_libs = sub.add_parser("libraries", help="List libraries (separate per-domain corpora)")
    p_libs.set_defaults(func=cmd_libraries)

    from research_rag.library_presets import PRESETS

    p_newlib = sub.add_parser("new_library", help="Create a library from a preset")
    p_newlib.add_argument("--preset", required=True, choices=sorted(PRESETS))
    p_newlib.set_defaults(func=cmd_new_library)

    p_ui = sub.add_parser("ui", help="Open the web interface (find papers, fetch by topic)")
    p_ui.add_argument("--port", type=int, default=8501)
    p_ui.set_defaults(func=cmd_ui)

    return parser


# Commands that cannot do their job without the local models. Checking first
# matters most for 'reclassify', which begins by resetting the taxonomy.
_NEEDS_OLLAMA = {
    "chat", "classify", "consolidate_taxonomy", "index", "pipeline", "query",
    "reclassify", "snowball",
}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.library not in library_slugs():
        parser.error(f"no library named '{args.library}' (have: {', '.join(library_slugs())})")
    set_active(args.library)
    try:
        if args.command in _NEEDS_OLLAMA or getattr(args, "gate", False):
            ensure_available()
        args.func(args)
    except OllamaUnavailable as exc:
        print(exc, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted. Finished papers are kept; the same command continues.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
