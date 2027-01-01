"""research_rag web interface (Streamlit).

Launch with ``python main.py ui`` (or ``run_ui.ps1``); it serves on
http://127.0.0.1:8501 only, never on the network.

Tabs:
  * Find & Ask   -- type a request; the local model picks the library, then
                    descends field -> subfield -> topic and lists papers (Find),
                    or writes a cited answer (Ask).
  * Fetch papers -- pick a library and search queries, press Start; papers are
                    downloaded, extracted, classified and indexed in the
                    background with live progress and a Stop button.
  * Browse       -- the library's tree with descriptors and paper titles.

This process owns the embedded Qdrant store, so run no other research_rag
command while the UI is open. While a fetch job runs, Find & Ask is paused
(one job at a time: the CPU and the vector store are shared).
"""
from __future__ import annotations

import re
import sys
import textwrap
import threading
import time
from collections import deque
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import json  # noqa: E402

import streamlit as st  # noqa: E402

from research_rag.library import (  # noqa: E402
    LibraryBusy,
    create_library,
    list_libraries,
    load_library,
    paper_count,
    use_library,
)
from research_rag.library_presets import PRESETS, create_from_preset, propose_fields  # noqa: E402

AUTO = "Auto (let the AI choose)"
MIN_PER_PAPER = 3.7  # measured ingest time per paper on this CPU box


# --------------------------------------------------------------------------- #
# Background fetch job (one per process, survives Streamlit reruns)
# --------------------------------------------------------------------------- #
class FetchJob:
    def __init__(self) -> None:
        self.thread: threading.Thread | None = None
        self.cancel = threading.Event()
        self.log: deque[str] = deque(maxlen=400)
        self.stage = ""
        self.stage_done = 0
        self.stage_total = 0
        self.query_done = 0
        self.query_total = 0
        self.library = ""
        self.started = 0.0
        self.finished = 0.0
        self.result: dict | None = None
        self.error: str | None = None

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def on_progress(self, stage: str, done: int, total: int, message: str) -> None:
        if stage == "query":
            self.query_done, self.query_total = done, total
        else:
            self.stage, self.stage_done, self.stage_total = stage, done, total

    def start(self, slug: str, queries: list[str], max_results: int, gate: bool) -> None:
        self.__init__()
        self.library = slug
        self.query_total = len(queries)
        self.started = time.time()
        self.thread = threading.Thread(
            target=self._run, args=(slug, queries, max_results, gate), daemon=True
        )
        self.thread.start()

    def _run(self, slug: str, queries: list[str], max_results: int, gate: bool) -> None:
        self.log.append("Loading the pipeline (first time can take a minute)...")
        try:
            from research_rag.llm import ensure_available
            from research_rag.pipeline import run_fetch

            ensure_available()
            _install_stdout_router().routes[threading.get_ident()] = _LogWriter(self.log)
            with use_library(slug):
                self.result = run_fetch(
                    queries, max_results=max_results, gate=gate,
                    on_progress=self._progress_and_log, cancel=self.cancel,
                )
        except Exception as exc:  # surfaced in the UI instead of killing the thread silently
            self.error = friendly_error(exc)
            self.log.append(f"ERROR: {self.error}")
        finally:
            _install_stdout_router().routes.pop(threading.get_ident(), None)
            self.finished = time.time()

    def _progress_and_log(self, stage: str, done: int, total: int, message: str) -> None:
        self.on_progress(stage, done, total, message)
        if message:
            self.log.append(message)


class _LogWriter:
    """File-like sink that appends complete lines to the job log."""

    def __init__(self, log: deque) -> None:
        self.log = log
        self.buf = ""

    def write(self, text: str) -> int:
        self.buf += text
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if line.strip():
                self.log.append(line)
        return len(text)

    def flush(self) -> None:
        pass


class _StdoutRouter:
    """sys.stdout replacement that sends prints from registered threads (the
    fetch job) to their log and everything else to the real stdout, so the
    pipeline's own print() progress lands in the UI without capturing
    unrelated output from other threads."""

    def __init__(self, original) -> None:
        self.original = original
        self.routes: dict[int, _LogWriter] = {}

    def write(self, text: str) -> int:
        target = self.routes.get(threading.get_ident(), self.original)
        return target.write(text)

    def flush(self) -> None:
        self.original.flush()

    def __getattr__(self, name):
        return getattr(self.original, name)


def _install_stdout_router() -> _StdoutRouter:
    if not isinstance(sys.stdout, _StdoutRouter) and type(sys.stdout).__name__ != "_StdoutRouter":
        sys.stdout = _StdoutRouter(sys.stdout)
    return sys.stdout


@st.cache_resource
def get_job() -> FetchJob:
    return FetchJob()


# --------------------------------------------------------------------------- #
# Cached helpers
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=30, show_spinner=False)
def ollama_status() -> tuple[bool, str]:
    from research_rag.llm.ollama_client import check_health

    return check_health(timeout=5)


@st.cache_data(show_spinner=False)
def paper_titles(papers_dir: str, _mtime: float) -> dict[str, dict]:
    """paper_id -> {title, authors, year} from a library's extracted records."""
    out: dict[str, dict] = {}
    for p in Path(papers_dir).glob("*/extracted/*.json"):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        out[rec.get("paper_id", p.stem)] = {
            "title": rec.get("title") or p.stem,
            "authors": ", ".join((rec.get("authors") or [])[:3]),
            "year": rec.get("year"),
        }
    return out


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def pretty(name: str | None) -> str:
    return (name or "").replace("_", " ")


def plain(text: str | None) -> str:
    """Escape markdown, so PDF text and titles show as written instead of as
    headings, links or formulas."""
    return re.sub(r"([\\`*_{}\[\]()#+\-!|$~<>:.])", r"\\\1", text or "")


def link_label(title: str) -> str:
    """Escape only what would break a [title](url) link; $...$ in titles is
    LaTeX and renders as such."""
    return re.sub(r"([\[\]])", r"\\\1", title)


def friendly_error(exc: Exception) -> str:
    from research_rag.llm import OllamaUnavailable

    if isinstance(exc, OllamaUnavailable):
        return str(exc)
    return qdrant_hint(exc) or f"{type(exc).__name__}: {exc}"


def flash(message: str) -> None:
    """Show ``message`` after the st.rerun() that follows; anything drawn
    before a rerun disappears immediately."""
    st.session_state["_flash"] = message


def qdrant_hint(exc: Exception) -> str | None:
    text = str(exc).lower()
    if "already accessed" in text:
        return (
            "The vector store is locked by another research_rag command "
            "(e.g. run_tier1_pilot.ps1 or a CLI run). Close it, then retry."
        )
    return None


# --------------------------------------------------------------------------- #
# Sidebar: status + libraries + create library
# --------------------------------------------------------------------------- #
def sidebar() -> None:
    st.sidebar.title("Research Library")
    ok, msg = ollama_status()
    (st.sidebar.success if ok else st.sidebar.error)("Local AI ready" if ok else msg)

    if "_flash" in st.session_state:
        st.sidebar.info(st.session_state.pop("_flash"))

    st.sidebar.subheader("Libraries")
    for lib in list_libraries():
        st.sidebar.markdown(f"**{lib.name}**  \n`{lib.slug}` - {n_papers(paper_count(lib))}")

    with st.sidebar.expander("Add a library"):
        existing = {l.slug for l in list_libraries()}
        presets = [k for k in PRESETS if k not in existing]
        if presets:
            choice = st.selectbox(
                "From a preset", presets, format_func=lambda k: PRESETS[k]["name"]
            )
            if st.button("Create preset library", width="stretch"):
                lib = create_from_preset(choice)
                flash(f"Created {lib.name}. Use 'Fetch papers' to fill it.")
                st.rerun()
            st.divider()
        custom_library_form(existing)


def custom_library_form(existing: set[str]) -> None:
    st.markdown("**Custom topic**")
    name = st.text_input("Name", placeholder="e.g. Plasma Physics", key="new_name")
    desc = st.text_area(
        "What should it cover?", key="new_desc",
        placeholder="e.g. magnetic confinement fusion, plasma diagnostics, laser-plasma interaction",
    )
    if st.button("Suggest main fields with AI", disabled=not (name and desc), width="stretch"):
        with st.spinner("The local model is proposing fields (can take a minute)..."):
            try:
                proposed = propose_fields(name, desc)
            except Exception as exc:
                st.error(friendly_error(exc))
                return
            # Never empty: the editor needs a row to know its columns.
            st.session_state.new_fields = [
                {"field": k, "description": v} for k, v in proposed.items()
            ] or [{"field": "", "description": ""}]
    fields = st.session_state.get("new_fields")
    if fields is None:
        return
    st.caption("Edit, add or remove fields. Papers are sorted into these, then grow sub-levels automatically.")
    edited = st.data_editor(fields, num_rows="dynamic", key="new_fields_editor", width="stretch")
    cats = st.text_input("arXiv categories (optional, comma separated)", placeholder="physics.plasm-ph")
    queries = st.text_area("Starter search queries (one per line)", key="new_queries")
    if st.button("Create library", type="primary", width="stretch"):
        seed = {}
        for row in edited:
            fname = (row.get("field") or "").strip()
            if fname:
                seed[fname.lower().replace(" ", "_")] = (row.get("description") or fname).strip()
        if not seed:
            st.error("Add at least one field.")
            return
        try:
            lib = create_library(
                name, desc, seed,
                arxiv_categories=[c.strip() for c in cats.split(",") if c.strip()],
                seed_queries=[q.strip() for q in queries.splitlines() if q.strip()],
            )
        except ValueError as exc:
            st.error(str(exc))
            return
        if lib.slug in existing:
            flash(f"Updated settings of existing library '{lib.slug}'.")
        else:
            flash(f"Created {lib.name}. Use 'Fetch papers' to fill it.")
        st.session_state.pop("new_fields", None)
        st.rerun()


# --------------------------------------------------------------------------- #
# Tab 1: Find & Ask
# --------------------------------------------------------------------------- #
HOW_LABELS = {"llm": "chosen by AI", "similarity": "closest match", "only option": "only option"}


def n_papers(n: int) -> str:
    return f"{n} paper" if n == 1 else f"{n} papers"


def render_route(result: dict) -> None:
    parts = [f"**{result['library_name']}** _({result['library_how']})_"]
    for step in result.get("steps", []):
        parts.append(f"{pretty(step['name'])} _({HOW_LABELS.get(step['how'], step['how'])})_")
    st.markdown("Route: " + "  →  ".join(parts))
    # A topic with too few matches is widened to its parent: say so, or the
    # route claims a narrower tree search than the one that was run.
    steps, used = result.get("steps", []), result.get("searched_path")
    if steps and used is not None and len(used) < len(steps):
        where = f"all of {pretty(used[-1])}" if used else "the whole library"
        st.caption(f"Too few papers in {pretty(steps[-1]['name'])}, so the tree search used {where}.")


def render_papers(papers: list[dict]) -> None:
    for i, p in enumerate(papers, 1):
        label = link_label(p["title"])
        title = f"[{label}]({p['url']})" if p.get("url") else label
        year = f" ({p['year']})" if p.get("year") else ""
        st.markdown(f"**{i}. {title}**{year}  \n{plain(p.get('authors'))}")
        path = " / ".join(pretty(x) for x in p.get("path", []) if x)
        if path:
            st.caption(path)
        if p.get("snippet"):
            with st.expander("Matching passage"):
                st.markdown(plain(p["snippet"]))


def render_answer(result: dict) -> None:
    if "error" in result:
        st.error(result["error"])
        return
    if result.get("library_name"):
        render_route(result)
    if result.get("answer"):
        from research_rag.query.query_engine import with_dollar_math

        st.markdown(with_dollar_math(result["answer"]))
    if result.get("note"):
        st.info(result["note"])
    if result.get("papers"):
        render_papers(result["papers"])
    elif result.get("citations"):
        st.markdown("**Sources** (numbered as cited in the answer)")
        render_papers([
            {**c, "path": [c.get("field"), c.get("subfield"), c.get("subsubfield")]}
            for c in result["citations"]
        ])


def run_request(request: str, mode: str, lib_choice: str, history: list[tuple[str, str]]) -> dict:
    from research_rag.query import answer_question
    from research_rag.query.navigator import choose_library, find_papers

    if lib_choice == AUTO:
        lib, how = choose_library(request)
        if lib is None:
            return {"error": "No library has papers yet. Use the 'Fetch papers' tab first."}
        how = "chosen by AI" if how == "llm" else ("only library" if how == "only option" else "closest match")
    else:
        lib, how = load_library(lib_choice), "selected"

    with use_library(lib.slug, timeout=2):
        if mode == "Find papers":
            result = find_papers(request, history=history or None)
        else:
            result = answer_question(request, history=history or None)
            result["steps"] = []
    result["library_name"] = lib.name
    result["library_slug"] = lib.slug
    result["library_how"] = how
    return result


def find_tab(job: FetchJob) -> None:
    libs = list_libraries()
    c1, c2, c3 = st.columns([2, 2, 1])
    mode = c1.radio(
        "Mode", ["Find papers", "Ask a question"], horizontal=True,
        help="Find: lists the most relevant papers (fast). Ask: writes an answer with citations (slower).",
    )
    names = {l.slug: l.name for l in libs}
    lib_choice = c2.selectbox(
        "Library", [AUTO] + list(names), format_func=lambda s: names.get(s, s)
    )
    if c3.button("New chat"):
        st.session_state.messages = []

    messages = st.session_state.setdefault("messages", [])
    for msg in messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                render_answer(msg["result"])

    if job.running:
        st.info("Papers are being fetched. Searching is paused until that finishes (or press Stop in 'Fetch papers').")
    request = st.chat_input(
        "Describe what you are working on, e.g. 'I am working on optical system design for compact cameras'",
        disabled=job.running,
    )
    if not request:
        return

    # Previous turns let follow-ups like "only the experimental ones" make sense.
    history = [
        (m["question"], m["result"].get("answer") or "Papers found: " + "; ".join(
            p["title"] for p in m["result"].get("papers", [])[:5]
        ))
        for m in messages if m["role"] == "assistant" and "question" in m and "error" not in m["result"]
    ][-3:]
    messages.append({"role": "user", "content": request})
    with st.chat_message("user"):
        st.markdown(request)
    with st.chat_message("assistant"):
        with st.spinner("The local model is searching the library step by step..."):
            try:
                result = run_request(request, mode, lib_choice, history)
            except LibraryBusy as exc:
                result = {"error": str(exc)}
            except Exception as exc:
                result = {"error": friendly_error(exc)}
        render_answer(result)
    messages.append({"role": "assistant", "question": request, "result": result})


# --------------------------------------------------------------------------- #
# Tab 2: Fetch papers
# --------------------------------------------------------------------------- #
def fetch_tab(job: FetchJob) -> None:
    if job.running or job.finished:
        job_panel(job)
        if job.running:
            return
        st.divider()

    libs = list_libraries()
    names = {l.slug: l.name for l in libs}
    slug = st.selectbox("Library to fill", list(names), format_func=lambda s: names[s], key="fetch_lib")
    lib = load_library(slug)
    if lib.arxiv_categories:
        st.caption(f"arXiv search limited to: {', '.join(lib.arxiv_categories)}")

    picked = st.multiselect(
        "Suggested searches", lib.seed_queries, default=lib.seed_queries[:2],
        help="Each search downloads up to N papers.",
    )
    own = st.text_area("Your own searches (one per line)", placeholder="freeform lens design for AR headsets")
    queries = picked + [q.strip() for q in own.splitlines() if q.strip()]

    c1, c2 = st.columns(2)
    per_query = c1.number_input("Papers per search", 1, 50, 5)
    gate = c2.checkbox(
        "AI relevance filter", value=True,
        help="The local model reads each title/abstract and skips off-topic papers before downloading.",
    )
    n = len(queries) * int(per_query)
    if queries:
        st.caption(
            f"Up to {n} papers. Roughly {n * MIN_PER_PAPER / 60:.1f} h at ~{MIN_PER_PAPER} min/paper "
            "on this computer (already-downloaded papers are skipped)."
        )
    if st.button("Start fetching", type="primary", disabled=not queries):
        job.start(slug, queries, int(per_query), gate)
        st.rerun()


@st.fragment(run_every=2)
def job_panel(job: FetchJob) -> None:
    lib_name = load_library(job.library).name if job.library else ""
    elapsed = (job.finished or time.time()) - job.started
    if job.running:
        st.subheader(f"Fetching into {lib_name}")
    elif job.error:
        st.error(f"Fetch stopped with an error: {job.error}")
    elif job.result and job.result.get("cancelled"):
        st.warning("Fetch stopped. Everything finished before the stop is searchable.")
    else:
        st.success(f"Fetch finished for {lib_name}.")

    st.progress(
        job.query_done / job.query_total if job.query_total else 0.0,
        text=f"Searches done: {job.query_done}/{job.query_total}  ·  elapsed {elapsed / 60:.0f} min",
    )
    if job.running and job.stage_total:
        st.progress(
            min(job.stage_done / job.stage_total, 1.0),
            text=f"Current step: {job.stage} {job.stage_done}/{job.stage_total}",
        )
    if job.result:
        r = job.result
        st.write(f"Downloaded {r['downloaded']}, classified {r['classified']}, indexed {r['indexed']} papers.")
    if job.running:
        if st.button("Stop", help="Stops after the paper currently being processed."):
            job.cancel.set()
        if job.cancel.is_set():
            st.caption("Stopping after the current paper...")
    st.code("\n".join(list(job.log)[-30:]) or "(starting...)", language=None)
    if not job.running and job.finished and st.session_state.get("_job_seen") != job.finished:
        st.session_state["_job_seen"] = job.finished
        st.rerun(scope="app")  # re-enable search + refresh counts


# --------------------------------------------------------------------------- #
# Tab 3: Browse
# --------------------------------------------------------------------------- #
def browse_tab() -> None:
    libs = list_libraries()
    names = {l.slug: l.name for l in libs}
    slug = st.selectbox("Library", list(names), format_func=lambda s: names[s], key="browse_lib")
    lib = load_library(slug)
    st.caption(lib.descriptor)
    try:
        tax = json.loads(lib.taxonomy_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        tax = {}
    fields = tax.get("fields") or {}
    if not fields:
        st.info("This library is empty. Fill it from the 'Fetch papers' tab.")
        return
    titles = paper_titles(str(lib.papers_dir), _mtime(lib.taxonomy_path))

    def count(node: dict) -> int:
        n = len(node.get("paper_ids", []))
        for key in ("subfields", "subsubfields"):
            n += sum(count(c) for c in (node.get(key) or {}).values())
        return n

    for fname, fdata in sorted(fields.items(), key=lambda kv: -count(kv[1])):
        with st.expander(f"{pretty(fname)}  ({n_papers(count(fdata))})"):
            st.caption(textwrap.shorten(fdata.get("descriptor", ""), 600, placeholder=" ..."))
            for sname, sdata in (fdata.get("subfields") or {}).items():
                st.markdown(f"**{pretty(sname)}** ({count(sdata)})")
                for ssname, ssdata in (sdata.get("subsubfields") or {}).items():
                    lines = []
                    for pid in ssdata.get("paper_ids", []):
                        t = titles.get(pid, {"title": pid})
                        year = f" ({t['year']})" if t.get("year") else ""
                        lines.append(f"    - {link_label(t['title'])}{year}")
                    st.markdown(f"- _{pretty(ssname)}_\n" + "\n".join(lines))


# --------------------------------------------------------------------------- #
def main() -> None:
    st.set_page_config(page_title="Research Library", layout="wide")
    job = get_job()
    sidebar()
    tab_find, tab_fetch, tab_browse = st.tabs(["Find & Ask", "Fetch papers", "Browse"])
    with tab_find:
        find_tab(job)
    with tab_fetch:
        fetch_tab(job)
    with tab_browse:
        browse_tab()


main()
