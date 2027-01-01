"""Step-by-step paper finding: library -> field -> subfield -> leaf -> papers.

A small local model is unreliable when shown the whole tree at once, so the
search descends one level at a time. At each level the model sees only a short
numbered list of the options (name + trimmed descriptor) and answers with a
number. If the reply cannot be parsed, the choice falls back to embedding
similarity between the request and the option descriptors, so a search always
completes.

``find_papers`` returns a ranked paper list (fast: a few short LLM calls, no
long answer). ``answer_question`` in query_engine remains the "ask" path.
"""
from __future__ import annotations

import math
import re

from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters

from research_rag.classifier.taxonomy import load_taxonomy
from research_rag.indexing import get_index
from research_rag.indexing.vector_store import get_qdrant_client
from research_rag.library import Library, active, list_libraries, paper_count
from research_rag.llm import ensure_available, generate
from research_rag.paper_ids import title_key

from .bm25_index import get_bm25
from .query_engine import (
    TOP_K,
    _RRF_K,
    _condense_question,
    _paper_url,
    _MIN_RELEVANCE_SCORE,
)

_OPTION_DESC_CHARS = 260
_MIN_ROUTED_PAPERS = 3

# How much each search counts in the ranking of ``find_papers``. Chosen with the
# experiment in evaluation/: the tree and the keywords help only as half votes.
_SEARCH_WEIGHTS = {"vector": 1.0, "tree": 0.5, "bm25": 0.5}
# Long papers fill many of the best chunks, so look at enough of them to find
# ``top_k`` different papers.
_CHUNKS_PER_SEARCH = 400

_embed_cache: dict[str, list[float]] = {}


# --------------------------------------------------------------------------- #
# One numbered choice
# --------------------------------------------------------------------------- #
def _short(text: str, limit: int = _OPTION_DESC_CHARS) -> str:
    text = (text or "").strip().replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "..."


def _parse_choice(reply: str, n: int) -> int | None:
    """First integer 1..n in the reply, as a 0-based index."""
    for m in re.finditer(r"\d+", reply or ""):
        k = int(m.group())
        if 1 <= k <= n:
            return k - 1
    return None


def _embed(text: str, query: bool = False) -> list[float]:
    from research_rag.indexing.embeddings import get_embedding_model

    key = ("q:" if query else "d:") + text
    if key not in _embed_cache:
        model = get_embedding_model()
        _embed_cache[key] = (
            model.get_query_embedding(text) if query else model.get_text_embedding(text)
        )
    return _embed_cache[key]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _embedding_choice(request: str, options: list[tuple[str, str]]) -> int:
    q = _embed(request, query=True)
    scores = [_cosine(q, _embed(f"{name.replace('_', ' ')}: {desc}")) for name, desc in options]
    return max(range(len(options)), key=lambda i: scores[i])


def choose(request: str, level_label: str, options: list[tuple[str, str]]) -> tuple[int, str]:
    """Pick one of ``options`` [(name, descriptor), ...] for the request.

    Returns (index, how) where how is "only option", "llm" or "similarity".
    """
    if len(options) == 1:
        return 0, "only option"
    listing = "\n".join(
        f"{i}. {name.replace('_', ' ')} -- {_short(desc)}"
        for i, (name, desc) in enumerate(options, 1)
    )
    prompt = (
        f"A researcher asks: \"{request}\"\n\n"
        f"Which {level_label} is the best place to look for papers that help "
        f"with this request?\n{listing}\n\n"
        "Reply with ONLY the number of the best option."
    )
    try:
        idx = _parse_choice(generate(prompt, max_tokens=32), len(options))
    except Exception:
        idx = None
    if idx is not None:
        return idx, "llm"
    return _embedding_choice(request, options), "similarity"


# --------------------------------------------------------------------------- #
# Level 0: which library
# --------------------------------------------------------------------------- #
def searchable_libraries() -> list[Library]:
    return [lib for lib in list_libraries() if paper_count(lib) > 0]


def _library_option(lib: Library) -> tuple[str, str]:
    fields = ", ".join(f.replace("_", " ") for f in lib.seed_fields)
    return lib.name, f"{lib.descriptor} Main areas: {fields}."


def choose_library(request: str) -> tuple[Library | None, str]:
    """Pick the library to search. Returns (library, how); library is None
    when no library holds any papers yet."""
    libs = searchable_libraries()
    if not libs:
        return None, "no libraries with papers"
    ensure_available()
    idx, how = choose(request, "research library", [_library_option(l) for l in libs])
    return libs[idx], how


# --------------------------------------------------------------------------- #
# Levels 1-3 inside the active library
# --------------------------------------------------------------------------- #
def _has_papers(node: dict) -> bool:
    if node.get("paper_ids"):
        return True
    for key in ("subfields", "subsubfields"):
        if any(_has_papers(c) for c in (node.get(key) or {}).values()):
            return True
    return False


def descend(request: str) -> list[dict]:
    """Walk the active library's taxonomy top-down. Returns one step per
    level: {"level", "name", "how", "options"}."""
    taxonomy = load_taxonomy()
    nodes = taxonomy.get("fields", {})
    steps: list[dict] = []
    for level_label, child_key in (
        ("main research field", "subfields"),
        ("subfield", "subsubfields"),
        ("specific topic", None),
    ):
        candidates = {k: v for k, v in (nodes or {}).items() if _has_papers(v)}
        if not candidates:
            break
        names = list(candidates)
        idx, how = choose(
            request, level_label,
            [(n, candidates[n].get("descriptor", "")) for n in names],
        )
        steps.append({"level": level_label, "name": names[idx], "how": how, "options": len(names)})
        if child_key is None:
            break
        nodes = candidates[names[idx]].get(child_key) or {}
    return steps


def _path_filters(path: list[str]) -> MetadataFilters:
    keys = ("field", "subfield", "subsubfield")
    return MetadataFilters(filters=[
        ExactMatchFilter(key=k, value=v) for k, v in zip(keys, path)
    ])


def routed_retrieve(
    request: str, path: list[str], chunks: int = TOP_K * 2
) -> tuple[list, list[str]]:
    """Retrieve inside the chosen branch, widening one level at a time while
    it yields fewer than ``_MIN_ROUTED_PAPERS`` distinct papers."""
    index = get_index()
    nodes: list = []
    used: list[str] = []
    for depth in range(len(path), 0, -1):
        used = path[:depth]
        try:
            nodes = index.as_retriever(
                similarity_top_k=chunks, filters=_path_filters(used)
            ).retrieve(request)
        except Exception:
            nodes = []
        if len({n.node.metadata.get("paper_id") for n in nodes}) >= _MIN_ROUTED_PAPERS:
            break
    return nodes, used


def _paper_key(node) -> str | None:
    meta = node.node.metadata
    return title_key(meta.get("title")) or meta.get("paper_id")  # two copies of a paper list once


def _best_per_paper(nodes: list, limit: int) -> list:
    """The first (best) chunk of each of the first ``limit`` papers."""
    best: dict[str, object] = {}
    for n in nodes:
        if n.node.metadata.get("paper_id"):
            best.setdefault(_paper_key(n), n)
    return list(best.values())[:limit]


def _search(request: str, path: list[str], limit: int) -> tuple[dict[str, list], list[str]]:
    """Run the three searches. Each returns one chunk per paper, best first.
    Also returns the branch the tree search ended up using."""
    if not get_qdrant_client().collection_exists(active().collection):
        return {name: [] for name in _SEARCH_WEIGHTS}, []  # papers sorted but not indexed yet
    index = get_index()
    vector = index.as_retriever(similarity_top_k=_CHUNKS_PER_SEARCH).retrieve(request)
    tree, used = routed_retrieve(request, path, _CHUNKS_PER_SEARCH) if path else ([], [])

    by_id: dict[str, object] = {}
    for n in vector:
        by_id.setdefault(n.node.metadata.get("paper_id"), n)
    bm25 = []
    for pid in get_bm25().search([request], top_k=limit * 2):  # spare ones for second copies
        if pid not in by_id:
            found = index.as_retriever(similarity_top_k=1, filters=MetadataFilters(
                filters=[ExactMatchFilter(key="paper_id", value=pid)])).retrieve(request)
            if not found:
                continue  # not indexed yet
            by_id[pid] = found[0]
        bm25.append(by_id[pid])
    lists = {"tree": tree, "vector": vector, "bm25": bm25}
    return {name: _best_per_paper(nodes, limit) for name, nodes in lists.items()}, used


def _merge_papers(lists: dict[str, list], limit: int) -> list:
    """Weighted reciprocal rank fusion, counted per paper. Per chunk, one long
    paper could take most of the places."""
    scores: dict[str, float] = {}
    best: dict[str, object] = {}
    for name in _SEARCH_WEIGHTS:  # vector first: it decides ties
        for rank, n in enumerate(lists[name]):
            key = _paper_key(n)
            scores[key] = scores.get(key, 0.0) + _SEARCH_WEIGHTS[name] / (_RRF_K + rank + 1)
            best.setdefault(key, n)
    return [best[k] for k in sorted(scores, key=lambda k: scores[k], reverse=True)[:limit]]


def _papers_from_nodes(nodes: list) -> list[dict]:
    papers: list[dict] = []
    for n in nodes:
        meta = n.node.metadata
        pid = meta["paper_id"]
        papers.append({
            "paper_id": pid,
            "title": meta.get("title", "Unknown"),
            "authors": meta.get("authors", ""),
            "year": meta.get("year"),
            "path": [meta.get("field"), meta.get("subfield"), meta.get("subsubfield")],
            "url": _paper_url(pid),
            "score": n.score,
            "snippet": n.node.get_content()[:400].strip().replace("\n", " "),
        })
    return papers


def find_papers(
    request: str,
    top_k: int = 8,
    history: list[tuple[str, str]] | None = None,
) -> dict:
    """Find papers for ``request`` in the ACTIVE library: vector search over all
    papers, helped by the branch the model picks in the tree and by keywords.

    Returns {"request", "steps", "searched_path", "papers", "note"}.
    """
    ensure_available()
    if history:
        request = _condense_question(request, history)
    steps = descend(request)
    path = [s["name"] for s in steps]

    lists, used = _search(request, path, top_k)
    merged = _merge_papers(lists, top_k)

    scores = [n.score for n in merged if n.score is not None]
    note = None
    if not merged:
        note = "No papers indexed in this library yet."
    elif max(scores, default=0.0) < _MIN_RELEVANCE_SCORE:
        note = (
            "Only weak matches were found. Try asking in English, or fetch papers on this topic."
        )
    return {
        "request": request,
        "steps": steps,
        "searched_path": used,
        "papers": _papers_from_nodes(merged),
        "note": note,
    }
