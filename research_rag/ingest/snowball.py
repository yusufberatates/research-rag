"""Snowball expansion: grow the corpus by following citations.

Starting from the papers already in the corpus, fetch each one's reference
list (via Semantic Scholar), ask the local LLM whether each referenced paper
is relevant to the active library's taxonomy (and which top-level field it fits),
ingest the relevant ones that have a whitelisted open-access PDF, then recurse
into their references -- breadth-first -- until a paper budget is hit.

Relevance + tier are judged against the *tree descriptors*, so the expansion
stays on-topic without a human in the loop. Honour ``--dry-run`` to see what
would be ingested without downloading anything.
"""
from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import asdict

import requests

from research_rag.classifier import classify_paper, summarize_paper
from research_rag.classifier.relevance import judge_relevance
from research_rag.classifier.seed_taxonomy import tier_for_field
from research_rag.config import SEMANTIC_SCHOLAR_API_KEY, SNOWBALL_REFS_PER_PAPER
from research_rag.downloader import download_candidates, semantic_scholar_client
from research_rag.downloader.corpus import known_keys
from research_rag.extractor import extract_paper
from research_rag.indexing import add_paper_to_index
from research_rag.paper_ids import identity_keys
from research_rag.pipeline import classify_topic, extract_topic, index_topic
from research_rag.storage import (
    all_extracted_json_paths,
    extracted_json_path,
    raw_dir,
    raw_pdf_path,
    write_json,
)

from .nightly import NightlyController

SNOWBALL_TOPIC = "snowball"
# Reference lookups that may fail in a row before the run stops and checkpoints.
MAX_LOOKUP_FAILURES = 5


def _ingest_candidate(cand_dict: dict, tier: int) -> dict | None:
    """Download + extract + classify + index one candidate. Returns its
    classification result, or None if it could not be fetched."""
    metas = download_candidates([cand_dict], topic=SNOWBALL_TOPIC, tier=tier)
    if not metas:
        return None
    paper_id = metas[0]["paper_id"]
    pdf_path = raw_pdf_path(SNOWBALL_TOPIC, paper_id)
    record = extract_paper(pdf_path, SNOWBALL_TOPIC, paper_id)
    summary = summarize_paper(record)
    result = classify_paper(record, summary)
    record["summary"] = summary
    record["field"] = result["field"]
    record["subfield"] = result["subfield"]
    record["subsubfield"] = result["subsubfield"]
    # Tier derives from the authoritative classified field, NOT the provisional
    # gate-time tier carried in via the download sidecar. A candidate judged
    # relevant-but-unmapped is gated at the run's --tier and would otherwise be
    # stored with that tier (e.g. a tier-2/3 paper permanently labeled tier 1).
    record["tier"] = result["tier"]
    # The record is written last: a paper without a field there is unfinished,
    # which is what _finish_interrupted looks for.
    add_paper_to_index(record, result["field"], result["subfield"], result["subsubfield"])
    write_json(extracted_json_path(SNOWBALL_TOPIC, paper_id), record)
    return result


def _finish_interrupted(nc: NightlyController) -> list[str]:
    """Complete papers an earlier run downloaded but did not classify. They count
    as part of the corpus, so the citation loop would never return to them. Returns their ids."""
    pending = []
    for pdf in raw_dir(SNOWBALL_TOPIC).glob("*.pdf"):
        path = extracted_json_path(SNOWBALL_TOPIC, pdf.stem)
        if not path.exists() or not json.loads(path.read_text(encoding="utf-8")).get("field"):
            pending.append(pdf.stem)
    if not pending:
        return []
    nc.log(f"Finishing {len(pending)} paper(s) left over from an interrupted run.")

    def show(stage: str, done: int, total: int, message: str) -> None:
        if message and "(skip)" not in message:
            nc.log(message)

    extract_topic(SNOWBALL_TOPIC, show)
    for paper_id in pending:
        path = extracted_json_path(SNOWBALL_TOPIC, paper_id)
        if path.exists():  # drop the provisional tier, as _ingest_candidate does
            write_json(path, {**json.loads(path.read_text(encoding="utf-8")), "tier": None})
    classify_topic(SNOWBALL_TOPIC, show)
    index_topic(SNOWBALL_TOPIC, show)
    return pending


def _corpus_seed_ids() -> list[str]:
    ids = []
    for p in all_extracted_json_paths():
        try:
            ids.append(json.loads(p.read_text(encoding="utf-8"))["paper_id"])
        except (OSError, KeyError, json.JSONDecodeError):
            continue
    return ids


def snowball(
    tier: int,
    max_papers: int,
    dry_run: bool = False,
    refs_per_paper: int = SNOWBALL_REFS_PER_PAPER,
    nightly: NightlyController | None = None,
) -> dict:
    """Citation-driven corpus expansion. See module docstring."""
    nc = nightly or NightlyController("snowball", enabled=False)
    corpus_keys = known_keys()
    seeds = _corpus_seed_ids()

    ckpt = nc.load_checkpoint() if (nc.enabled and not dry_run) else None
    if ckpt:
        queue = deque(ckpt.get("queue", []))
        seen = set(ckpt.get("seen", []))
        ingested = int(ckpt.get("ingested", 0))
        nc.log(f"Resuming: {ingested} ingested, {len(queue)} queued.")
    else:
        queue = deque(seeds)
        seen = set(seeds)
        ingested = 0

    would_ingest = 0
    decisions: list[dict] = []
    processed = 0
    lookup_failures = 0  # in a row
    pid: str | None = None  # paper whose references are being followed
    judging: str | None = None  # reference being judged or ingested

    def stop() -> dict:
        """Save where we are. The paper and reference in progress go back in
        the queue, so resuming does not skip them."""
        if pid is not None:
            queue.appendleft(pid)
        if judging is not None:
            seen.discard(judging)
        if nc.enabled and not dry_run:
            nc.save_checkpoint(
                {"tier": tier, "queue": list(queue), "seen": list(seen), "ingested": ingested}
            )
            nc.log("Checkpoint saved; resume with the same command.")
        else:
            nc.log("No checkpoint saved (checkpoints need --nightly and no --dry-run).")
        return {
            "ingested": ingested, "would_ingest": would_ingest,
            "interrupted": True, "decisions": decisions[:25],
        }

    # max_papers <= 0 means "run until the citation queue empties or the user
    # stops with Ctrl+C" -- i.e. limitless ingestion.
    unlimited = max_papers <= 0
    cap = "unlimited" if unlimited else max_papers

    nc.log(
        f"Snowball start: tier<={tier}, max_papers={cap}, "
        f"dry_run={dry_run}, seeds={len(seeds)}."
    )
    if not SEMANTIC_SCHOLAR_API_KEY:
        nc.log(
            "WARNING: no Semantic Scholar API key set -- reference fetching uses "
            "the throttled keyless pool and will be slow / 429-heavy. Set "
            "SEMANTIC_SCHOLAR_API_KEY (or data/s2_api_key.txt) for reliable snowball."
        )
    try:
        if not dry_run:
            for paper_id in _finish_interrupted(nc):
                if paper_id not in queue:  # follow its references too
                    queue.append(paper_id)
                    seen.add(paper_id)
        while queue and (unlimited or ingested < max_papers):
            pid = queue.popleft()
            ref = semantic_scholar_client.paper_ref(pid)
            if not ref:
                # Distinguish "id type we can't follow" from "no references":
                # without this log an unattended run silently snowballs from
                # only a subset of seeds/candidates and no one ever knows.
                nc.log(f"skip: cannot resolve a Semantic Scholar ref for id {pid!r}")
                pid = None
                continue
            t0 = time.monotonic()
            try:
                refs = semantic_scholar_client.get_references(ref, limit=refs_per_paper)
            except requests.RequestException as exc:
                lookup_failures += 1
                if lookup_failures >= MAX_LOOKUP_FAILURES:
                    raise  # an outage: stop with a checkpoint, do not drain the queue
                nc.log(f"Could not fetch references of {pid} ({type(exc).__name__}); will try again later.")
                queue.append(pid)
                pid = None
                continue
            lookup_failures = 0
            nc.log(f"Checking {len(refs)} reference(s) of {pid}; {len(queue)} paper(s) left in the queue.")
            for cand in refs:
                if not unlimited and ingested >= max_papers:
                    break
                if cand.paper_id in seen:
                    continue
                seen.add(cand.paper_id)
                cand_keys = identity_keys(asdict(cand))
                if cand_keys & corpus_keys:
                    continue  # already in the corpus, perhaps under another id
                judging = cand.paper_id
                relevant, field = judge_relevance(cand.title, cand.abstract)
                if not relevant:
                    nc.log(f"  off-topic: {cand.title[:70]}")
                    judging = None
                    continue
                # Unknown field -> assume in-scope for this run; classify_paper
                # assigns the authoritative field/tier after ingest.
                ctier = tier_for_field(field) if field else tier
                if ctier > tier:
                    nc.log(f"  outside tier {tier}: {cand.title[:70]} ({field})")
                    judging = None
                    continue
                if dry_run:
                    would_ingest += 1
                    decisions.append({"title": cand.title, "field": field, "tier": ctier})
                    nc.log(f"[dry-run] would ingest: {cand.title[:70]} -> {field} (tier {ctier})")
                    judging = None
                    continue
                try:
                    result = _ingest_candidate(asdict(cand), ctier)
                except (requests.RequestException, OSError):
                    raise  # backend, network or disk trouble: stop and checkpoint
                except Exception as exc:
                    # Trouble with this one paper (e.g. a damaged PDF).
                    nc.log(f"skip: could not ingest {cand.title[:70]} ({type(exc).__name__}: {exc})")
                    result = None
                judging = None
                if result is not None:
                    ingested += 1
                    corpus_keys |= cand_keys
                    queue.append(cand.paper_id)
                    nc.log(
                        f"Ingested {ingested}/{cap}: {cand.title[:70]} -> "
                        f"{result['field']} (tier {result['tier']})"
                    )
            pid = None
            processed += 1
            nc.throttle(time.monotonic() - t0)
            if not dry_run and processed % nc.batch_size == 0:
                nc.save_checkpoint(
                    {"tier": tier, "queue": list(queue), "seen": list(seen), "ingested": ingested}
                )
                nc.log(f"Checkpoint: {ingested} ingested, {len(queue)} queued.")
    except KeyboardInterrupt:
        nc.log("Interrupted.")
        return stop()
    except Exception as exc:
        # A backend error that outlived the LLM/S2 client retries (e.g. Ollama
        # stays down, disk full) must NOT vaporize a multi-hour unattended run:
        # checkpoint what we have, log it, and stop cleanly so a plain re-run
        # resumes from here instead of starting over with a raw traceback.
        nc.log(f"Stopped on {type(exc).__name__}: {exc}")
        return stop()

    if not dry_run:
        nc.clear_checkpoint()
        nc.notify("Snowball complete", f"Tier {tier}: ingested {ingested} papers.")
    nc.log(f"Snowball done: ingested={ingested}, would_ingest={would_ingest}.")
    return {
        "ingested": ingested,
        "would_ingest": would_ingest,
        "tier": tier,
        "dry_run": dry_run,
        "decisions": decisions[:25],
    }
