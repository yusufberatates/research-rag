"""Libraries: separate per-domain corpora above the 3-level taxonomy.

The hierarchy is::

    Library -> main field -> subfield -> sub-subfield -> papers

Each library (e.g. quantum_radar, optics, condensed_matter) has its own paper
folder, taxonomy.json, Qdrant collection, seed fields, relevance scope and
arXiv categories, described by ``data/libraries/<slug>/library.json``.

The original quantum-radar corpus is the ``quantum_radar`` library and keeps
its legacy locations (``data/papers``, ``data/taxonomy/taxonomy.json``,
collection ``research_rag_papers``), so it needs no migration or re-index.

Exactly one library is *active* at a time per process. Every path / collection
/ seed lookup in the pipeline goes through :func:`active`. Switch with
:func:`use_library` (a context manager holding a process-wide lock, so a
background fetch job and the UI can never interleave two libraries) or, for
the single-shot CLI, :func:`set_active`.
"""
from __future__ import annotations

import json
import re
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

from research_rag.config import DATA_DIR, PAPERS_DIR, QDRANT_COLLECTION, TAXONOMY_PATH

LIBRARIES_DIR = DATA_DIR / "libraries"
DEFAULT_LIBRARY = "quantum_radar"

# Generic off-topic examples for the relevance gate; a library may override.
DEFAULT_OFFTOPIC_EXAMPLES = (
    "biology, medicine, finance, linguistics, unrelated machine learning"
)


class LibraryBusy(RuntimeError):
    """Another thread (e.g. a running fetch job) holds the active library."""


@dataclass
class Library:
    slug: str
    name: str
    descriptor: str
    papers_dir: Path
    taxonomy_path: Path
    collection: str
    seed_fields: dict[str, str]
    tier_by_field: dict[str, int] = field(default_factory=dict)
    default_tier: int = 2
    relevance_scope: str = ""
    offtopic_examples: str = DEFAULT_OFFTOPIC_EXAMPLES
    arxiv_categories: list[str] = field(default_factory=list)
    seed_queries: list[str] = field(default_factory=list)

    @property
    def dir(self) -> Path:
        return LIBRARIES_DIR / self.slug

    def to_json(self) -> dict:
        data = asdict(self)
        # Store paths relative to data/ so the project folder can move.
        data["papers_dir"] = _rel(self.papers_dir)
        data["taxonomy_path"] = _rel(self.taxonomy_path)
        return data

    @classmethod
    def from_json(cls, data: dict) -> "Library":
        data = dict(data)
        data["papers_dir"] = DATA_DIR / data["papers_dir"]
        data["taxonomy_path"] = DATA_DIR / data["taxonomy_path"]
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in data.items() if k in known})


def _rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(DATA_DIR.resolve()).as_posix()
    except ValueError:
        return str(p)


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "library"


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
_cache: dict[str, Library] = {}


def _library_file(slug: str) -> Path:
    return LIBRARIES_DIR / slug / "library.json"


def save_library(lib: Library) -> None:
    from research_rag.storage import write_json  # storage imports this module

    lib.dir.mkdir(parents=True, exist_ok=True)
    lib.papers_dir.mkdir(parents=True, exist_ok=True)
    write_json(_library_file(lib.slug), lib.to_json())
    _cache[lib.slug] = lib


def _legacy_quantum_radar() -> Library:
    """The pre-existing corpus, at its original locations."""
    from research_rag.classifier.seed_taxonomy import (
        DEFAULT_TIER,
        LEGACY_OFFTOPIC_EXAMPLES,
        LEGACY_RELEVANCE_SCOPE,
        SEED_FIELDS,
        TIER_BY_FIELD,
    )

    return Library(
        slug=DEFAULT_LIBRARY,
        name="Quantum Radar & Sensing",
        descriptor=(
            "Quantum radar, quantum illumination, quantum LiDAR, Rydberg atomic "
            "RF receivers, quantum detection theory, and the enabling hardware: "
            "parametric amplifiers (JPA/JTWPA), squeezed/entangled microwave and "
            "optical sources, single-photon and homodyne detectors."
        ),
        papers_dir=PAPERS_DIR,
        taxonomy_path=TAXONOMY_PATH,
        collection=QDRANT_COLLECTION,
        seed_fields=dict(SEED_FIELDS),
        tier_by_field=dict(TIER_BY_FIELD),
        default_tier=DEFAULT_TIER,
        relevance_scope=LEGACY_RELEVANCE_SCOPE,
        offtopic_examples=LEGACY_OFFTOPIC_EXAMPLES,
        arxiv_categories=[],
        seed_queries=[
            "quantum illumination",
            "quantum radar microwave entanglement",
            "Josephson traveling wave parametric amplifier",
            "Rydberg atom microwave receiver",
            "quantum lidar",
            "two-mode squeezed vacuum microwave",
            "quantum hypothesis testing target detection",
        ],
    )


def load_library(slug: str) -> Library:
    if slug in _cache:
        return _cache[slug]
    path = _library_file(slug)
    if path.exists():
        lib = Library.from_json(json.loads(path.read_text(encoding="utf-8")))
    elif slug == DEFAULT_LIBRARY:
        lib = _legacy_quantum_radar()
        save_library(lib)
    else:
        raise KeyError(f"No library named '{slug}'. Known: {', '.join(library_slugs())}")
    _cache[slug] = lib
    return lib


def library_slugs() -> list[str]:
    slugs = {DEFAULT_LIBRARY}
    if LIBRARIES_DIR.exists():
        slugs |= {p.parent.name for p in LIBRARIES_DIR.glob("*/library.json")}
    return sorted(slugs)


def list_libraries() -> list[Library]:
    return [load_library(s) for s in library_slugs()]


def create_library(
    name: str,
    descriptor: str,
    seed_fields: dict[str, str],
    *,
    slug: str | None = None,
    tier_by_field: dict[str, int] | None = None,
    relevance_scope: str = "",
    arxiv_categories: list[str] | None = None,
    seed_queries: list[str] | None = None,
) -> Library:
    """Create (or overwrite the settings of) a library stored under
    ``data/libraries/<slug>/``. Existing papers/taxonomy are left untouched."""
    slug = slug or slugify(name)
    if slug == DEFAULT_LIBRARY:
        raise ValueError(f"'{DEFAULT_LIBRARY}' is the built-in library; pick another name.")
    if _library_file(slug).exists() and load_library(slug).name != name:
        raise ValueError(
            f"The library '{load_library(slug).name}' already uses the folder '{slug}'; pick another name."
        )
    base = LIBRARIES_DIR / slug
    lib = Library(
        slug=slug,
        name=name,
        descriptor=descriptor,
        papers_dir=base / "papers",
        taxonomy_path=base / "taxonomy.json",
        collection=f"rr_{slug}",
        seed_fields=seed_fields,
        # New libraries: every seeded field is core (tier 1) unless told otherwise.
        tier_by_field=tier_by_field or {f: 1 for f in seed_fields},
        default_tier=2,
        relevance_scope=relevance_scope or (
            f"You are curating a research corpus on {name}: {descriptor}"
        ),
        arxiv_categories=list(arxiv_categories or []),
        seed_queries=list(seed_queries or []),
    )
    save_library(lib)
    return lib


def paper_count(lib: Library) -> int:
    """Papers attached to the library's taxonomy tree (read straight from disk,
    so it is safe to call without activating the library)."""
    if not lib.taxonomy_path.exists():
        return 0
    try:
        tax = json.loads(lib.taxonomy_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0
    return len({
        pid
        for f in tax.get("fields", {}).values()
        for s in f.get("subfields", {}).values()
        for ss in s.get("subsubfields", {}).values()
        for pid in ss.get("paper_ids", [])
    })


# --------------------------------------------------------------------------- #
# Active library
# --------------------------------------------------------------------------- #
_active_slug = DEFAULT_LIBRARY
_active_lock = threading.RLock()


def active() -> Library:
    return load_library(_active_slug)


def set_active(slug: str) -> Library:
    """Switch the process-wide active library (single-threaded CLI use)."""
    global _active_slug
    lib = load_library(slug)
    _active_slug = slug
    return lib


@contextmanager
def use_library(slug: str, timeout: float | None = None):
    """Activate ``slug`` for the duration of the block, exclusively.

    ``timeout`` (seconds) bounds the wait for another holder; on expiry
    :class:`LibraryBusy` is raised instead of blocking forever.
    """
    global _active_slug
    acquired = _active_lock.acquire(timeout=-1 if timeout is None else timeout)
    if not acquired:
        raise LibraryBusy("Another task is using the libraries; try again when it finishes.")
    previous = _active_slug
    try:
        lib = set_active(slug)
        yield lib
    finally:
        _active_slug = previous
        _active_lock.release()
