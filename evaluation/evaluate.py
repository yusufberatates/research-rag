"""Retrieval experiment: which search finds the right papers?

    python evaluation/evaluate.py run            run every method on questions.json (resumable)
    python evaluation/evaluate.py sheet          write the blind marking sheet (HTML)
    python evaluation/evaluate.py score NAME=MARKS [NAME=MARKS ...]
                                                 score the marks copied from the sheet, per judge

Add --followup for the second experiment (questions_followup.json), which compares
Find papers before and after its new ranking.

Working files go to data/evaluation, which is not in the repository: the sheet
holds abstracts. Use the project's .venv and close the web interface first.
"""
from __future__ import annotations

import hashlib
import html
import json
import math
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
HERE = ROOT / "evaluation"
QUESTIONS = HERE / "questions.json"
RESULTS = HERE / "results.json"
WORK = ROOT / "data" / "evaluation"

K = 8  # papers per list, as in the web interface
METHODS = {
    "tree": "Tree only",
    "vector": "Vector only",
    "bm25": "Keywords only (BM25)",
    "vector_bm25": "Vector + keywords, no tree",
    "find": "Find papers (tree + vector + keywords)",  # as it was during the experiment
}
MAIN = "find"  # the method the others are compared with
FOLLOWUP_METHODS = {
    "vector": "Vector only",
    "no_tree": "New ranking without the tree",
    "before": "Find papers before",
    "after": "Find papers after",
}


def use_followup() -> None:
    global QUESTIONS, RESULTS, WORK, METHODS, MAIN
    QUESTIONS, RESULTS = HERE / "questions_followup.json", HERE / "results_followup.json"
    WORK, METHODS, MAIN = WORK / "followup", FOLLOWUP_METHODS, "after"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def fuse(lists: list[list[str]], k: int = K) -> list[str]:
    """Reciprocal rank fusion of ranked id lists (same constant as the app)."""
    scores: dict[str, float] = {}
    for ids in lists:
        for rank, pid in enumerate(ids):
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (60 + rank + 1)
    return sorted(scores, key=lambda p: scores[p], reverse=True)[:k]


def find_before(question: str, path: list[str]) -> list:
    """The ranking of Find papers until 2027-01: chunks of the three searches
    merged with equal weight, then cut to papers. Kept here for comparison."""
    from research_rag.query import navigator, query_engine as qe

    routed, _ = navigator.routed_retrieve(question, path) if path else ([], [])
    flat = qe._flat_retrieve(question)
    covered = {n.node.metadata.get("paper_id") for n in routed + flat}
    return qe._rrf_merge([routed, flat, qe._bm25_augment([question], covered)], K * 4)


def search_all(question: str, records: dict[str, dict]) -> dict:
    """The top papers of every method. The model picks the branch once, and the
    tree-only list and Find papers share that choice."""
    from research_rag.indexing import get_index
    from research_rag.paper_ids import title_key
    from research_rag.query import navigator
    from research_rag.query.bm25_index import get_bm25

    def key(pid: str) -> str:
        return title_key(records[pid]["title"]) or pid

    first: dict[str, str] = {}
    for pid in sorted(records):
        first.setdefault(key(pid), pid)

    def distinct(ids, k: int) -> list[str]:  # two copies of a paper count once
        return list(dict.fromkeys(first[key(p)] for p in ids))[:k]

    def chunks_to_papers(nodes, k: int) -> list[str]:
        return distinct((n.node.metadata["paper_id"] for n in nodes), k)

    start = time.time()
    steps = navigator.descend(question)
    route_seconds = time.time() - start
    path = [s["name"] for s in steps]
    _, branch = navigator.routed_retrieve(question, path)
    find = chunks_to_papers(find_before(question, path), K)
    if MAIN == "after":
        found, _ = navigator._search(question, path, K)
        lists = {"vector": chunks_to_papers(found["vector"], K),
                 "no_tree": chunks_to_papers(navigator._merge_papers({**found, "tree": []}, K), K),
                 "before": find, "after": chunks_to_papers(navigator._merge_papers(found, K), K)}
        return {"steps": steps, "branch": branch, "route_seconds": round(route_seconds, 1), "lists": lists}

    wide = 400  # chunks; enough for 20 different papers
    index = get_index()
    vector = chunks_to_papers(index.as_retriever(similarity_top_k=wide).retrieve(question), 20)
    tree = chunks_to_papers(index.as_retriever(
        similarity_top_k=wide, filters=navigator._path_filters(branch)).retrieve(question), K)
    bm25 = distinct(get_bm25().search([question], top_k=40), 20)
    lists = {"tree": tree, "vector": vector[:K], "bm25": bm25[:K],
             "vector_bm25": fuse([vector, bm25]), "find": find}
    empty = [m for m, ids in lists.items() if not ids]
    if empty:
        raise RuntimeError(f"no papers from {empty} for: {question}")
    return {"steps": steps, "branch": branch, "route_seconds": round(route_seconds, 1), "lists": lists}


def load_records() -> dict[str, dict]:
    from research_rag.storage import all_extracted_json_paths

    records = (_load(p) for p in all_extracted_json_paths())
    return {r["paper_id"]: r for r in records if r.get("field")}


def run() -> None:
    from research_rag.config import OLLAMA_LLM_MODEL
    from research_rag.library import use_library
    from research_rag.storage import write_json

    spec, out = _load(QUESTIONS), WORK / "runs.json"
    runs = _load(out) if out.exists() else {"model": OLLAMA_LLM_MODEL, "k": K, "questions": {}}
    if runs["model"] != OLLAMA_LLM_MODEL:
        sys.exit(f"{out} was made with {runs['model']}; move it away to start again")
    WORK.mkdir(parents=True, exist_ok=True)
    with use_library(spec["library"]):
        records = load_records()
        runs["papers"] = len(records)
        for q in spec["questions"]:
            if q["id"] not in runs["questions"]:
                runs["questions"][q["id"]] = search_all(q["question"], records)
                write_json(out, runs)
                print(q["id"], "done", flush=True)  # no results here: the judge may be watching


# --------------------------------------------------------------------------- #
# sheet
# --------------------------------------------------------------------------- #
def pool(runs: dict) -> dict[str, list[str]]:
    """Every paper any method returned, in an order that says nothing about
    which method found it or how high it was ranked."""
    return {
        qid: sorted({p for ids in r["lists"].values() for p in ids},
                    key=lambda p: hashlib.sha256(f"{qid}{p}".encode()).hexdigest())
        for qid, r in runs["questions"].items()
    }


def sheet_order(questions: list[dict]) -> list[dict]:
    """One question per main field in turn, so stopping early still covers all."""
    fields: dict[str, list[dict]] = {}
    for q in questions:
        fields.setdefault(q["field"], []).append(q)
    depth = max(len(qs) for qs in fields.values())
    return [qs[i] for i in range(depth) for qs in fields.values() if i < len(qs)]


def sheet() -> None:
    from research_rag.library import use_library

    spec, runs = _load(QUESTIONS), _load(WORK / "runs.json")
    with use_library(spec["library"]):
        records = load_records()
    papers, parts = pool(runs), []
    questions = [q for q in sheet_order(spec["questions"]) if q["id"] in papers]
    for n, q in enumerate(questions, 1):
        cards = []
        for i, pid in enumerate(papers[q["id"]]):
            r = records[pid]
            text = re.sub(r"\s+", " ", r.get("abstract") or "").strip()
            text = text or "(no abstract; start of the paper) " + re.sub(r"\s+", " ", r["full_text"][:1200])
            buttons = "".join(
                f'<label><input type="radio" name="{q["id"]}-{i}" value="{v}"><span>{label}</span></label>'
                for v, label in ((2, "Relevant"), (1, "Partly"), (0, "Not relevant")))
            cards.append(f'<article><h3>{html.escape(r["title"])} <small>{r.get("year") or ""}</small></h3>'
                         f"<details><summary>Abstract</summary><p>{html.escape(text)}</p></details>"
                         f'<div class="marks">{buttons}</div></article>')
        parts.append(f'<section data-q="{q["id"]}" data-n="{len(cards)}"><h2><small>{n} of {len(questions)}</small>'
                     f'{html.escape(q["question"])}</h2>{"".join(cards)}</section>')
    run_id = hashlib.sha256(json.dumps(papers, sort_keys=True).encode()).hexdigest()[:8]
    page = (Path(__file__).parent / "sheet.html").read_text(encoding="utf-8")
    page = page.replace("{{RUN}}", run_id).replace("{{SECTIONS}}", "\n".join(parts))
    out = WORK / "marking_sheet.html"
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}: {len(questions)} questions, {sum(map(len, papers.values()))} papers to mark")


# --------------------------------------------------------------------------- #
# score
# --------------------------------------------------------------------------- #
def parse_marks(text: str, papers: dict[str, list[str]]) -> dict[str, dict[str, int]]:
    """``q01:2010...`` per question, one digit per paper in sheet order. Only
    completely marked questions count; ``-`` is a paper without a mark."""
    marks = {}
    for qid, digits in re.findall(r"(q\d+):([012-]+)", text):
        if qid not in papers or len(digits) != len(papers[qid]):
            raise ValueError(f"{qid}: {len(digits)} marks for {len(papers.get(qid, []))} papers")
        if "-" not in digits:
            marks[qid] = {p: int(d) for p, d in zip(papers[qid], digits)}
    return marks


def metrics(ranked: list[str], marks: dict[str, int], k: int = K) -> dict[str, float]:
    """A paper marked Partly or Relevant counts as relevant; nDCG also uses the
    difference between them. Recall is relative to the papers any method found."""
    relevant = sum(m > 0 for m in marks.values())
    hits = sum(marks[p] > 0 for p in ranked[:k])
    dcg = sum(marks[p] / math.log2(i + 2) for i, p in enumerate(ranked[:k]))
    ideal = sum(m / math.log2(i + 2) for i, m in enumerate(sorted(marks.values(), reverse=True)[:k]))
    return {"precision": hits / k, "recall": hits / relevant, "ndcg": dcg / ideal}


def interval(differences: list[float], rounds: int = 10000) -> list[float]:
    """95% bootstrap interval of a mean difference over the questions."""
    rng, n = random.Random(0), len(differences)
    means = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(rounds))
    return [round(means[int(rounds * 0.025)], 3), round(means[int(rounds * 0.975) - 1], 3)]


def agreement(a: dict[str, dict[str, int]], b: dict[str, dict[str, int]]) -> dict:
    """How far two judges agree: same mark, same side of relevant / not
    relevant, and Cohen's kappa with linear weights (0 is chance, 1 is full)."""
    pairs = [(a[q][p], b[q][p]) for q in a if q in b for p in a[q]]
    n = len(pairs)
    first, second = ([sum(pair[i] == m for pair in pairs) / n for m in range(3)] for i in (0, 1))
    observed = sum(abs(x - y) for x, y in pairs) / n
    chance = sum(first[x] * second[y] * abs(x - y) for x in range(3) for y in range(3))
    return {"papers": n, "same_mark": round(sum(x == y for x, y in pairs) / n, 3),
            "same_side": round(sum((x > 0) == (y > 0) for x, y in pairs) / n, 3),
            "weighted_kappa": round(1 - observed / chance, 3) if chance else None}


def score_all(judges: dict[str, str]) -> dict:
    from research_rag.storage import write_json

    runs = _load(WORK / "runs.json")
    scores = {name: score(name, path) for name, path in judges.items()}
    names = list(scores)
    result = {"model": runs["model"], "papers": runs["papers"], "k": K, "judges": scores,
              "agreement": {f"{x} / {y}": agreement(scores[x]["marks"], scores[y]["marks"])
                            for i, x in enumerate(names) for y in names[i + 1:]},
              "routes": {q: [s["name"] for s in r["steps"]] for q, r in runs["questions"].items()},
              "lists": {q: r["lists"] for q, r in runs["questions"].items()}}
    write_json(RESULTS, result)
    print("agreement", result["agreement"])
    return result


def score(name: str, marks_file: str) -> dict:
    from research_rag.library import use_library

    spec, runs = _load(QUESTIONS), _load(WORK / "runs.json")
    marks = parse_marks(Path(marks_file).read_text(encoding="utf-8"), pool(runs))
    with use_library(spec["library"]):
        records = load_records()
    usable = [q for q in marks if any(marks[q].values())]  # recall needs a relevant paper
    if not usable:
        sys.exit("no completely marked question with a relevant paper yet")
    per_question = {q: {m: metrics(runs["questions"][q]["lists"][m], marks[q]) for m in METHODS} for q in usable}

    def mean(values) -> float:
        values = list(values)
        return round(sum(values) / len(values), 3)

    table = {m: {x: mean(per_question[q][m][x] for q in usable) for x in ("precision", "recall", "ndcg")} for m in METHODS}
    against = {m: interval([per_question[q][MAIN]["ndcg"] - per_question[q][m]["ndcg"] for q in usable])
               for m in METHODS if m != MAIN}

    # Added after the first scores: Find papers often returns fewer than K papers,
    # which costs it nDCG, so also compare the places every method always fills.
    def top4(q: str, m: str) -> float:
        return metrics(runs["questions"][q]["lists"][m], marks[q], 4)["ndcg"]

    added_later = {
        "papers_returned": {m: mean(len(runs["questions"][q]["lists"][m]) for q in usable) for m in METHODS},
        "ndcg_top4": {m: mean(top4(q, m) for q in usable) for m in METHODS},
        f"{MAIN}_minus_method_ndcg_top4_95": {m: interval([top4(q, MAIN) - top4(q, m) for q in usable])
                                              for m in METHODS if m != MAIN}}

    def share(q: str, depth: int) -> float:  # relevant papers that sit under the model's choice
        path = [s["name"] for s in runs["questions"][q]["steps"]][:depth]
        good = [records[p] for p, m in marks[q].items() if m]
        return sum([r["field"], r["subfield"], r["subsubfield"]][:depth] == path for r in good) / len(good)

    routing = {level: {"reached_a_relevant_paper": mean(share(q, d) > 0 for q in usable),
                       "share_of_relevant_papers": mean(share(q, d) for q in usable)}
               for d, level in ((1, "main field"), (2, "subfield"), (3, "topic"))}
    print(f"\n{name}: {len(usable)} questions")
    result = {"questions_scored": len(usable),
              "questions_without_a_relevant_paper": sorted(set(marks) - set(usable)),
              "methods": table, f"{MAIN}_minus_method_ndcg_95": against, "routing": routing,
              "added_later": added_later,
              "per_question": per_question, "marks": marks}
    for m, label in METHODS.items():
        print(f"{label:40}" + "".join(f"{x} {table[m][x]:.2f}  " for x in table[m]))
    print(json.dumps({f"{MAIN} minus method, nDCG 95%": against, "routing": routing}, indent=1))
    return result


if __name__ == "__main__":
    arguments = [a for a in sys.argv[1:] if a != "--followup"]
    if len(arguments) < len(sys.argv) - 1:
        use_followup()
    command, *rest = arguments or [""]
    if command == "score" and rest and all("=" in r for r in rest):
        score_all(dict(r.split("=", 1) for r in rest))
    elif command in ("run", "sheet") and not rest:
        {"run": run, "sheet": sheet}[command]()
    else:
        sys.exit(__doc__)
