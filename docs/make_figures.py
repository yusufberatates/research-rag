"""Regenerate the figures in docs/images from real data.

    python docs/make_figures.py                     # redraw all figures
    python docs/make_figures.py --trace "question"  # re-run the example query first

Run it with the project's virtual environment. ``corpus.svg`` is drawn from the
extracted records in data/papers and is skipped when there are none.
``query_trace.svg`` is drawn from docs/examples/query_trace.json, the recorded
output of one real query. ``--trace`` needs Ollama and an indexed corpus.
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
import time
from collections import Counter
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
IMAGES = ROOT / "docs" / "images"
TRACE = ROOT / "docs" / "examples" / "query_trace.json"

INK, MUTED, HAIR, SURFACE, PANEL = "#191919", "#666666", "#d9d9d9", "#ffffff", "#f6f7f9"
BLUE, BLUE_WASH = "#257de0", "#e9f2fd"
ORANGE = "#f47230"
FONT = "'Segoe UI', Helvetica, Arial, sans-serif"


# --------------------------------------------------------------------------- #
# SVG helpers
# --------------------------------------------------------------------------- #
class Svg:
    def __init__(self, width: int, height: int, title: str) -> None:
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" font-family="{FONT}">',
            f"<title>{escape(title)}</title>",
            '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            f'markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{MUTED}"/>'
            "</marker></defs>",
            f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
        ]

    def text(self, x, y, s, size=13, color=INK, weight=400, anchor="start") -> None:
        self.parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def rect(self, x, y, w, h, fill=SURFACE, stroke=HAIR, r=8, dash="") -> None:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}"{d}/>'
        )

    def arrow(self, points, dash="") -> None:
        d = "M" + " L".join(f"{x} {y}" for x, y in points)
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<path d="{d}" fill="none" stroke="{MUTED}" stroke-width="1.5" '
            f'stroke-linejoin="round" marker-end="url(#arrow)"{extra}/>'
        )

    def box(self, x, y, w, h, title, lines=(), llm=False) -> None:
        self.rect(x, y, w, h, fill=BLUE_WASH if llm else SURFACE, stroke=BLUE if llm else "#b5b5b5")
        self.text(x + 12, y + 23, title, 14, weight=600)
        for i, line in enumerate(lines):
            self.text(x + 12, y + 43 + i * 17, line, 12, MUTED)

    def bar(self, x, y, w, h, color) -> None:
        """Horizontal bar: square at the baseline, rounded at the data end."""
        r = min(4, w)
        self.parts.append(
            f'<path d="M{x} {y}h{w - r}a{r} {r} 0 0 1 {r} {r}v{h - 2 * r}a{r} {r} 0 0 1 -{r} {r}h-{w - r}z" '
            f'fill="{color}"/>'
        )

    def save(self, name: str) -> None:
        IMAGES.mkdir(parents=True, exist_ok=True)
        (IMAGES / name).write_text("\n".join([*self.parts, "</svg>", ""]), encoding="utf-8")
        print(f"wrote docs/images/{name}")


def pretty(name: str) -> str:
    return name.replace("_", " ")


def clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


# --------------------------------------------------------------------------- #
# 1. Architecture
# --------------------------------------------------------------------------- #
def architecture() -> None:
    s = Svg(1200, 712, "research_rag architecture: corpus building and question answering")
    s.text(24, 36, "How research_rag works", 20, weight=600)
    s.text(24, 58, "Papers are fetched from the internet; every model and every index runs on your own machine.", 13, MUTED)
    s.rect(916, 24, 14, 14, BLUE_WASH, BLUE, 3)
    s.text(938, 36, "step decided or written by the LLM", 12, MUTED)
    s.rect(916, 46, 14, 14, SURFACE, "#b5b5b5", 3)
    s.text(938, 58, "no LLM: rules, embeddings, search", 12, MUTED)

    # trust boundary
    s.rect(24, 84, 156, 186, PANEL, "#b5b5b5", 10, "5 4")
    s.text(34, 108, "INTERNET", 11, MUTED, 600)
    s.box(32, 120, 140, 56, "arXiv", ["search, PDFs"])
    s.box(32, 190, 140, 56, "Semantic Scholar", ["search, citations"])
    for i, line in enumerate(["Snowball mode sends", "each new paper's", "references back", "through the gate."]):
        s.text(34, 296 + i * 17, line, 12, MUTED)
    s.rect(200, 84, 976, 604, "none", "#b5b5b5", 10, "5 4")
    s.text(216, 108, "YOUR MACHINE", 11, MUTED, 600)

    # build
    s.text(216, 134, "1  Build the corpus, once per paper", 15, weight=600)
    y, h, w, gap = 150, 96, 172, 19
    steps = [
        ("Relevance gate", ["reads title + abstract,", "drops off-topic papers", "before download"], True),
        ("Guarded download", ["allowed hosts only, also", "after redirects; real PDFs", "only; SHA-256 log"], False),
        ("Extract text", ["PyMuPDF text layer,", "OCR for scanned pages"], False),
        ("Summarize + classify", ["field, then subfield,", "then leaf; may add new", "subfields and leaves"], True),
        ("Chunk + embed", ["800-token chunks,", "nomic-embed-text,", "tagged with the path"], False),
    ]
    xs = [216 + i * (w + gap) for i in range(5)]
    for x, (title, lines, llm) in zip(xs, steps):
        s.box(x, y, w, h, title, lines, llm)
    s.arrow([(180, y + h / 2), (xs[0] - 2, y + h / 2)])
    for a, b in zip(xs, xs[1:]):
        s.arrow([(a + w, y + h / 2), (b - 2, y + h / 2)])

    # stores
    sy, sh = 306, 92
    stores = [
        (xs[0], 2 * w + gap, "Paper records (JSON)", ["title, authors, year, full text, summary,", "and the taxonomy path assigned to the paper"]),
        (xs[2], 2 * w + gap, "Taxonomy tree (JSON)", ["field > subfield > leaf; every node carries a short", "written descriptor, so routing never re-reads papers"]),
        (xs[4], w, "Vector store (Qdrant)", ["chunks + embeddings,", "filterable by path"]),
    ]
    for x, sw, title, lines in stores:
        s.rect(x, sy, sw, sh, PANEL, "#8c8c8c", 14)
        s.text(x + 14, sy + 28, title, 14, weight=600)
        for i, line in enumerate(lines):
            s.text(x + 14, sy + 50 + i * 17, line, 12, MUTED)
    s.arrow([(xs[2] + 40, y + h), (xs[2] + 40, 276), (xs[1] + 120, 276), (xs[1] + 120, sy - 2)])
    s.arrow([(xs[3] + w / 2, y + h), (xs[3] + w / 2, sy - 2)])
    s.arrow([(xs[4] + w / 2, y + h), (xs[4] + w / 2, sy - 2)])

    # answer
    s.text(216, 444, "2  Answer a question", 15, weight=600)
    s.box(216, 512, 132, 78, "Question", ["from the web UI", "or command line"])
    rx, rw, rh = 396, 262, 62
    retrievers = [
        (460, "Route down the tree", ["compares descriptors level by level"], True),
        (534, "Search all chunks", ["catches papers filed in another branch"], False),
        (608, "Keyword search (BM25)", ["catches exact terms and acronyms"], False),
    ]
    for ry, title, lines, llm in retrievers:
        s.box(rx, ry, rw, rh, title, lines, llm)
        s.arrow([(348, 551), (372, 551), (372, ry + rh / 2), (rx - 2, ry + rh / 2)])
        s.arrow([(rx + rw, ry + rh / 2), (682, ry + rh / 2), (682, 551), (704, 551)])
    s.box(706, 508, 186, 86, "Rank fusion", ["merges the three lists,", "favors core-field papers,", "keeps 9 chunks at most"])
    s.arrow([(892, 551), (914, 551)])
    s.box(916, 494, 244, 114, "Write the answer", ["sees only the retrieved excerpts,", "numbered by paper; the answer", "cites [1], [2] and the same numbers", "head the source list"], True)
    s.arrow([(xs[2] + 60, sy + sh), (xs[2] + 60, 428), (560, 428), (560, 458)])
    s.save("architecture.svg")


# --------------------------------------------------------------------------- #
# 2. Trace of one real query
# --------------------------------------------------------------------------- #
def record_trace(question: str | None) -> None:
    """Run ``question`` for real and store what each stage returned. Without a
    question, record only Find papers again and keep the stored answer."""
    from research_rag.library import use_library
    from research_rag.query import navigator, query_engine

    old = json.loads(TRACE.read_text(encoding="utf-8")) if question is None else None
    question = question or old["question"]
    lists: dict[str, list] = {}
    search = navigator._search

    def spy(*args):
        found, used = search(*args)
        for name, key in (("routed", "tree"), ("flat", "vector"), ("bm25", "bm25")):
            lists[name] = [
                {"title": n.node.metadata["title"], "field": n.node.metadata["field"],
                 "score": round(n.score or 0, 3)} for n in found[key]
            ]
        return found, used

    navigator._search = spy
    try:
        lib, _ = navigator.choose_library(question)
        with use_library(lib.slug):
            start = time.time()
            found = navigator.find_papers(question)
            find_seconds = time.time() - start
            if old:
                ask = old["ask"]
            else:
                start = time.time()
                answer = query_engine.answer_question(question)
                ask = {"seconds": round(time.time() - start), **answer}
    finally:
        navigator._search = search
    for paper in found["papers"]:
        paper.pop("snippet")  # keep the papers' own text out of the repository
    TRACE.parent.mkdir(parents=True, exist_ok=True)
    TRACE.write_text(json.dumps({
        "question": question, "model": query_engine.OLLAMA_LLM_MODEL, "library": lib.name,
        "find": {"seconds": round(find_seconds), "steps": found["steps"],
                 "searched_path": found["searched_path"], "papers": found["papers"], "lists": lists},
        "ask": ask,
    }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {TRACE.relative_to(ROOT)}")


def query_trace() -> None:
    from research_rag.paper_ids import title_key

    t = json.loads(TRACE.read_text(encoding="utf-8"))
    find, ask = t["find"], t["ask"]
    lines = [ln for para in ask["answer"].splitlines() if para.strip() for ln in textwrap.wrap(para.strip(), 82)]
    panel = max(28 + 18 * len(lines), 48 + 30 * len(ask["citations"]))
    papers = find["papers"]
    b = 560 + 24 * len(papers)  # top of part B
    s = Svg(1200, b + 86 + panel, f"What happened when research_rag was asked: {t['question']}")
    s.text(24, 36, "One real question, step by step", 20, weight=600)
    s.text(24, 58, f"Recorded output, not a mock-up. LLM: {t['model']} on a laptop CPU. "
           "The same question was given to two separate functions.", 13, MUTED)
    s.rect(24, 78, 1152, 46, BLUE_WASH, BLUE)
    s.text(40, 107, f"“{t['question']}”", 16, weight=600)

    # descent
    s.text(24, 160, f"A  Find papers ({find['seconds']} s): descend the tree, one choice at a time", 15, weight=600)
    steps = [{"level": "library", "name": t["library"], "options": None}, *find["steps"]]
    w = 264
    for i, step in enumerate(steps):
        x = 24 + i * (w + 32)
        s.rect(x, 174, w, 74, stroke="#b5b5b5")
        how = {"llm": "chosen by the LLM", "similarity": "closest descriptor", "only option": "only option"}
        n = step["options"]
        note = f"{how[step['how']]} from {n}" if n and n > 1 else ("only option" if n else "")
        s.text(x + 12, 194, step["level"], 12, MUTED)
        s.text(x + 12, 215, clip(pretty(step["name"]), 34), 14, weight=600)
        s.text(x + 12, 236, note, 12, MUTED)
        if i:
            s.arrow([(x - 32, 211), (x - 2, 211)])

    # retrieval lists
    s.text(24, 286, "Retrieve in three ways", 15, weight=600)
    widened = len(find["searched_path"]) < len(find["steps"])
    s.text(24, 306, "Papers found by each search, with their similarity to the question (0 to 1)." + (
        " The chosen topic held too few papers, so its parent was searched." if widened else ""), 12, MUTED)
    branch = pretty((find["searched_path"] or ["none"])[-1])
    names = {"routed": f"Inside the branch: {branch}", "flat": "Whole corpus", "bm25": "Keyword match (BM25)"}
    for i, (key, label) in enumerate(names.items()):
        x = 24 + i * 392
        s.rect(x, 320, 368, 150, PANEL)
        s.text(x + 12, 342, label, 13, weight=600)
        best: dict[str, tuple[str, float]] = {}  # one entry per paper, not per chunk
        for hit in find["lists"][key]:
            best.setdefault(title_key(hit["title"]) or hit["title"], (hit["title"], hit["score"]))
        for j, (title, score) in enumerate(list(best.values())[:5]):
            y = 364 + j * 22
            s.text(x + 12, y, clip(title, 46), 12)
            s.text(x + 356, y, f"{score:.2f}", 12, MUTED, anchor="end")
        if not best:
            s.text(x + 12, 364, "no matches", 12, MUTED)

    # output of Find: the merged list; "on_topic" is added to the trace afterwards
    judged = [p["on_topic"] for p in papers if "on_topic" in p]
    s.text(24, 502, "Output of Find: merged by rank, whole corpus counts double" + (
        f", {sum(judged)} of {len(judged)} on topic (judged by Claude, an AI)" if judged else ""), 15, weight=600)
    s.rect(24, 514, 1152, 12 + 24 * len(papers))
    for j, p in enumerate(papers):
        y, off = 536 + j * 24, p.get("on_topic") is False
        s.text(38, y, f"{j + 1}.", 12, MUTED)
        s.text(62, y, clip(p["title"], 130), 12, MUTED if off else INK)
        if off:
            s.text(1162, y, "off topic", 12, weight=600, anchor="end")

    # answer
    s.text(24, b + 30, f"B  Ask a question ({ask['seconds']} s): an answer with numbered sources", 15, weight=600)
    s.text(24, b + 50, "A separate run with its own search. Its sources are not the list above.", 12, MUTED)
    s.rect(24, b + 62, 560, panel, BLUE_WASH, BLUE)
    for j, line in enumerate(lines):
        s.text(38, b + 88 + j * 18, line, 13)
    s.rect(608, b + 62, 568, panel)
    s.text(622, b + 86, "Sources the answer was written from", 13, weight=600)
    for j, c in enumerate(ask["citations"]):
        y = b + 110 + j * 30
        s.text(622, y, f"[{c['number']}]", 12, weight=600)
        s.text(652, y, f"{clip(c['title'], 78)}", 12)
        s.text(652, y + 14, f"{c['year']}, {pretty(c['field'])}", 11, MUTED)
    s.save("query_trace.svg")


# --------------------------------------------------------------------------- #
# 3. The corpus
# --------------------------------------------------------------------------- #
def corpus() -> None:
    from research_rag.library import active
    from research_rag.storage import all_extracted_json_paths

    records = [json.loads(p.read_text(encoding="utf-8")) for p in all_extracted_json_paths()]
    records = [r for r in records if r.get("field")]
    if not records:
        print("no classified papers in data/papers; corpus.svg left as it is")
        return
    lib = active()
    fields = Counter({f: 0 for f in lib.seed_fields})
    fields.update(r["field"] for r in records)
    leaves = {(r["field"], r["subfield"], r["subsubfield"]) for r in records}
    years = Counter(r["year"] for r in records if r.get("year"))

    s = Svg(1200, 520, f"The {lib.name} corpus")
    s.text(24, 36, f"The example corpus: {lib.name}", 20, weight=600)
    s.text(24, 58, "Classified by the local model with no manual labels. Counts are papers.", 13, MUTED)
    tiles = [
        (f"{len(records):,}", "papers"), (f"{sum(r['num_pages'] for r in records):,}", "pages read"),
        (str(len({(a, b) for a, b, _ in leaves})), "subfields"), (str(len(leaves)), "leaf topics"),
    ]
    for i, (value, label) in enumerate(tiles):
        s.text(24 + i * 150, 116, value, 32, weight=600)
        s.text(24 + i * 150, 138, label, 13, MUTED)

    s.text(24, 190, "Papers per main field", 15, weight=600)
    ordered = fields.most_common()
    x0, scale = 236, 290 / ordered[0][1]
    s.parts.append(f'<path d="M{x0} 206V{206 + 40 * len(ordered)}" stroke="{HAIR}"/>')
    for i, (name, n) in enumerate(ordered):
        y = 214 + i * 40
        s.text(x0 - 10, y + 15, pretty(name), 13, anchor="end")
        if n:
            s.bar(x0, y, n * scale, 20, BLUE)
        s.text(x0 + n * scale + 8, y + 15, n, 13)

    s.text(640, 190, "Papers per publication year", 15, weight=600)
    first, last = min(years), max(years)
    base, top, left, right = 474, 214, 672, 1176
    step, tick = (right - left) / (last - first + 1), 10
    vmax = -(-max(years.values()) // tick) * tick
    for v in range(0, vmax + 1, tick):
        y = base - (base - top) * v / vmax
        s.parts.append(f'<path d="M{left} {y}H{right}" stroke="{HAIR}"/>')
        s.text(left - 8, y + 4, v, 12, MUTED, anchor="end")
    for year in range(first, last + 1):
        h = (base - top) * years[year] / vmax
        x = left + (year - first) * step
        if h:
            r = min(3, h)
            bw = step - 3
            s.parts.append(
                f'<path d="M{x:.1f} {base}v-{h - r:.1f}a{r} {r} 0 0 1 {r} -{r}h{bw - 2 * r:.1f}'
                f'a{r} {r} 0 0 1 {r} {r}v{h - r:.1f}z" fill="{BLUE}"/>'
            )
        if year % 5 == 0:
            s.text(x + step / 2, base + 20, year, 12, MUTED, anchor="middle")
    s.save("corpus.svg")


# --------------------------------------------------------------------------- #
# 4. The retrieval experiment
# --------------------------------------------------------------------------- #
def evaluation() -> None:
    results = ROOT / "evaluation" / "results.json"
    if not results.exists():
        return
    judges = json.loads(results.read_text(encoding="utf-8"))["judges"]
    labels = {"vector": "Vector only", "vector_bm25": "Vector + keywords, no tree", "bm25": "Keywords only",
              "find": "Old Find papers (tree + both)", "tree": "Tree only"}
    names = {"author_with_ai": "Judge: author with AI help", "claude": "Judge: Claude (AI)"}
    s = Svg(1200, 452, "Ranking quality of five searches, scored by two judges")
    s.text(24, 36, "First experiment: plain vector search ranked papers best, for both judges", 20, weight=600)
    s.text(24, 58, "Mean nDCG of the top 8 papers over 30 questions. 1 is a perfect ranking; higher is better.", 13, MUTED)
    for i, (judge, color) in enumerate(zip(names, (BLUE, ORANGE))):
        s.rect(24 + i * 220, 78, 12, 12, color, color, r=3)
        s.text(42 + i * 220, 89, names[judge], 13)
    x0, scale = 250, 860
    bottom = 112 + 64 * len(labels)
    for tick in (0, 0.25, 0.5, 0.75, 1):
        x = x0 + tick * scale
        s.parts.append(f'<path d="M{x} 106V{bottom}" stroke="{HAIR}"/>')
        s.text(x, bottom + 18, f"{tick:g}", 12, MUTED, anchor="middle")
    for i, (method, label) in enumerate(labels.items()):
        y = 116 + i * 64
        s.text(x0 - 12, y + 25, label, 13, anchor="end")
        for j, (judge, color) in enumerate(zip(names, (BLUE, ORANGE))):
            value = judges[judge]["methods"][method]["ndcg"]
            s.bar(x0, y + j * 21, value * scale, 19, color)
            s.text(x0 + value * scale + 8, y + j * 21 + 14, f"{value:.2f}", 12)
    s.save("evaluation.svg")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trace", metavar="QUESTION", help="re-run the example query and record its output")
    parser.add_argument("--trace-find", action="store_true", help="record only the Find papers half again")
    args = parser.parse_args()
    if args.trace or args.trace_find:
        record_trace(args.trace)
    architecture()
    query_trace()
    corpus()
    evaluation()


if __name__ == "__main__":
    main()
