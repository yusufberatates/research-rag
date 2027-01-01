"""Hierarchical vector index over the paper corpus.

"Hierarchical" here means every chunk (node) carries field/subfield
metadata mirroring the classifier's taxonomy. A single Qdrant collection
is used, and retrieval narrows the search by filtering on
field/subfield metadata first (see research_rag.query.query_engine) --
this avoids the overhead of one collection per subfield while still
giving field -> subfield -> chunk routing.
"""
from __future__ import annotations

import json

from llama_index.core import Document, Settings, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter, SentenceWindowNodeParser
from qdrant_client import models

from research_rag.config import INDEX_MODE
from research_rag.library import active

from .embeddings import get_embedding_model
from .vector_store import get_qdrant_client, get_vector_store

Settings.embed_model = get_embedding_model()

if INDEX_MODE == "sentence_window":
    # Each node = one sentence; retrieval swaps it for a ±3-sentence window via
    # MetadataReplacementPostProcessor in the query engine. Better retrieval
    # quality but ~10x more nodes — requires reset_index + re-index after switching.
    Settings.node_parser = SentenceWindowNodeParser(window_size=3)
else:
    Settings.node_parser = SentenceSplitter(chunk_size=800, chunk_overlap=100)

# Metadata is embedded with every chunk and must fit inside it, so the author
# list of a large collaboration (hundreds of names) is shortened.
_MAX_AUTHORS = 20

# One index per Qdrant collection (i.e. per library).
_indexes: dict[str, VectorStoreIndex] = {}


def load_or_create_index() -> VectorStoreIndex:
    collection = active().collection
    if collection not in _indexes:
        storage_context = StorageContext.from_defaults(vector_store=get_vector_store())
        _indexes[collection] = VectorStoreIndex.from_vector_store(
            vector_store=storage_context.vector_store,
            embed_model=Settings.embed_model,
        )
    return _indexes[collection]


def get_index() -> VectorStoreIndex:
    return load_or_create_index()


def _author_string(authors: list[str] | None) -> str:
    authors = authors or []
    shown = ", ".join(authors[:_MAX_AUTHORS])
    return f"{shown}, et al." if len(authors) > _MAX_AUTHORS else shown


def indexed_paths() -> dict[str, set[tuple]]:
    """paper_id -> the (field, subfield, subsubfield) paths its chunks carry in
    the active library's collection. Empty if nothing was indexed yet."""
    client, collection = get_qdrant_client(), active().collection
    paths: dict[str, set[tuple]] = {}
    if not client.collection_exists(collection):
        return paths
    keys = ["paper_id", "field", "subfield", "subsubfield"]
    offset = None
    while True:
        points, offset = client.scroll(
            collection, limit=1000, offset=offset, with_payload=keys, with_vectors=False
        )
        for p in points:
            payload = p.payload or {}
            if payload.get("paper_id"):
                paths.setdefault(payload["paper_id"], set()).add(
                    tuple(payload.get(k) for k in keys[1:])
                )
        if offset is None:
            return paths


def retag_paper(record: dict, field: str, subfield: str, subsubfield: str) -> int:
    """Move an indexed paper to another taxonomy path by rewriting its chunks'
    metadata, without embedding anything again. Returns the number of chunks
    changed (0 if the paper is not indexed)."""
    client, collection = get_qdrant_client(), active().collection
    if not client.collection_exists(collection):
        return 0
    tags = {
        "field": field, "subfield": subfield, "subsubfield": subsubfield,
        "tier": record.get("tier"),
    }
    points, _ = client.scroll(
        collection, limit=100_000, with_payload=["_node_content"], with_vectors=False,
        scroll_filter=models.Filter(must=[models.FieldCondition(
            key="paper_id", match=models.MatchValue(value=record["paper_id"])
        )]),
    )
    for p in points:
        payload = dict(tags)
        # llama-index restores a node's metadata from this JSON copy, not from
        # the filterable keys above, so both have to change.
        content = (p.payload or {}).get("_node_content")
        if content:
            node = json.loads(content)
            node.setdefault("metadata", {}).update(tags)
            payload["_node_content"] = json.dumps(node)
        client.set_payload(collection, payload=payload, points=[p.id])
    return len(points)


def add_paper_to_index(
    extracted_record: dict,
    field: str,
    subfield: str,
    subsubfield: str = "",
) -> None:
    """Embed and insert one paper's full text into the index, tagging
    every resulting chunk with hierarchy + citation metadata.

    Idempotent: any chunks previously indexed for this ``paper_id`` are
    removed first (keyed on the document id), so re-running ``index`` never
    accumulates duplicate chunks.
    """
    index = load_or_create_index()
    paper_id = extracted_record["paper_id"]

    metadata = {
        "paper_id": paper_id,
        "title": extracted_record.get("title", ""),
        "authors": _author_string(extracted_record.get("authors")),
        "year": extracted_record.get("year"),
        "topic": extracted_record.get("topic", ""),
        "field": field,
        "subfield": subfield,
        "subsubfield": subsubfield,
        "tier": extracted_record.get("tier"),
    }

    # Upsert: drop any existing nodes for this paper before re-inserting.
    try:
        index.delete_ref_doc(paper_id, delete_from_docstore=True)
    except Exception:
        # Nothing indexed yet for this paper (or backend has no record) -- fine.
        pass

    document = Document(
        text=extracted_record.get("full_text", ""),
        metadata=metadata,
        doc_id=paper_id,
    )
    index.insert(document)

    # Invalidate BM25 cache so the next query sees this paper.
    try:
        from research_rag.query.bm25_index import reset_bm25
        reset_bm25()
    except Exception:
        pass
