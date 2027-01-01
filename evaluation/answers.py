"""Check the answers of "Ask a question" against the sources they cite.

  python evaluation/answers.py run                 # ask every question (about 5 minutes each)
  python evaluation/answers.py sheet               # text file with every sentence and the excerpts
  python evaluation/answers.py score <marks.txt>   # count the marks

The answers and the excerpts the model saw go to data/evaluation/answers/, which
is not in git. The rules are in evaluation/README.md. Sentences are split here,
by code, so the judge cannot skip one. One line of marks per question:

  a01 yes ssp-n        does it answer the question (yes, partly, no), then one mark
                       per sentence: s supported, p partly, n not supported,
                       - makes no claim about the subject
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.evaluate import interval  # noqa: E402

QUESTIONS = ROOT / "evaluation" / "questions_answers.json"
RESULTS = ROOT / "evaluation" / "results_answers.json"
WORK = ROOT / "data" / "evaluation" / "answers"
MARKER = re.compile(r"\[\d+(?:\s*[,;\u2013-]\s*\d+)*\]")
_ABBREVIATION = re.compile(r"(?:\b(?:e\.g|i\.e|et al|vs|cf|approx|Fig|Eq|Ref|Dr)|\b[A-Z])\.$")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sentences(answer: str) -> list[str]:
    """The answer cut into sentences. Nothing is dropped; a citation that
    stands after the full stop stays with the sentence before it."""
    out: list[str] = []
    for line in answer.splitlines():
        start = 0
        for m in re.finditer(r"[.!?][\"')*]*((?:\s*\[\d[\d,;\s\u2013-]*\])*)[.]?(?=\s|$)", line):
            if not m[1] and _ABBREVIATION.search(line[start:m.start() + 1]):
                continue
            if re.fullmatch(r"\s*[*#-]*\s*\d+[.]", line[start:m.end()]):
                continue  # the number of a list entry
            out.append(line[start:m.end()].strip())
            start = m.end()
        out.append(line[start:].strip())
    return [s for s in out if s]


def run() -> None:
    from research_rag.config import OLLAMA_LLM_MODEL
    from research_rag.library import use_library
    from research_rag.query import query_engine as engine
    from research_rag.storage import write_json

    spec, out = _load(QUESTIONS), WORK / "answers.json"
    done = _load(out) if out.exists() else {"model": OLLAMA_LLM_MODEL, "answers": {}}
    if done["model"] != OLLAMA_LLM_MODEL:
        sys.exit(f"{out} was made with {done['model']}; move it away to start again")
    WORK.mkdir(parents=True, exist_ok=True)
    seen: list = []
    write_answer = engine._synthesize_with_citations

    def spy(question: str, nodes: list) -> str:  # keep exactly what the model was given
        seen[:] = [[n.node.get_content()[:engine.EXCERPT_CHARS] for n in group]
                   for group in engine._group_by_paper(nodes)]
        return write_answer(question, nodes)

    engine._synthesize_with_citations = spy
    with use_library(spec["library"]):
        for q in spec["questions"]:
            if q["id"] not in done["answers"]:
                seen.clear()
                done["answers"][q["id"]] = {**engine.answer_question(q["question"]), "excerpts": list(seen)}
                write_json(out, done)
                print(q["id"], "done", flush=True)


def sheet() -> None:
    answers, lines = _load(WORK / "answers.json")["answers"], []
    for q in _load(QUESTIONS)["questions"]:
        a = answers[q["id"]]
        lines += [f"\n######## {q['id']} {q['question']}", *(f"({i}) {s}" for i, s in enumerate(sentences(a["answer"]), 1))]
        for c, texts in zip(a["citations"], a["excerpts"]):
            lines += [f"--- [{c['number']}] {c['title']} ({c['year']})", *(re.sub(r"\s+", " ", t) for t in texts)]
    (WORK / "sheet.txt").write_text("\n".join(lines), encoding="utf-8")
    print(WORK / "sheet.txt")


def parse_marks(text: str, counts: dict[str, int]) -> dict[str, tuple[str, str]]:
    marks = {}
    for line in text.splitlines():
        if line.strip():
            qid, answered, row = line.split()
            if answered not in ("yes", "partly", "no") or set(row) - set("spn-"):
                raise ValueError(f"cannot read: {line}")
            if len(row) != counts[qid]:
                raise ValueError(f"{qid}: {len(row)} marks for {counts[qid]} sentences")
            marks[qid] = (answered, row)
    if missing := counts.keys() - marks.keys():
        raise ValueError(f"no marks for {sorted(missing)}")
    return marks


def summarize(questions: list[dict], texts: dict[str, str], marks: dict[str, tuple[str, str]]) -> dict:
    def part(in_library: bool) -> dict:
        ids = [q["id"] for q in questions if q["in_library"] == in_library]
        claims = [(mark, bool(MARKER.search(s))) for i in ids
                  for s, mark in zip(sentences(texts[i]), marks[i][1]) if mark != "-"]
        per_answer = [row.count("s") / n for i in ids if (n := len(row := marks[i][1].replace("-", "")))]
        return {
            "questions": len(ids), "answered": {k: sum(marks[i][0] == k for i in ids) for k in ("yes", "partly", "no")},
            "claims": len(claims), **{name: sum(m == k for m, _ in claims) for k, name in
                                      (("s", "supported"), ("p", "partly"), ("n", "not_supported"))},
            "claims_without_citation": sum(not cited for _, cited in claims),
            "answers_with_every_claim_supported": sum(x == 1 for x in per_answer),
            "supported_share_per_answer_95": interval(per_answer) if per_answer else None,
        }

    return {"in_library": part(True), "not_in_library": part(False)}


def score(marks_file: str) -> None:
    spec, run_ = _load(QUESTIONS), _load(WORK / "answers.json")
    texts = {k: v["answer"] for k, v in run_["answers"].items()}
    marks = parse_marks(Path(marks_file).read_text(encoding="utf-8"), {k: len(sentences(t)) for k, t in texts.items()})
    summary = summarize(spec["questions"], texts, marks)
    answers = [{**q, "answered": marks[q["id"]][0],
                "sentences": [{"text": s, "mark": m} for s, m in zip(sentences(texts[q["id"]]), marks[q["id"]][1])],
                "sources": [c["title"] for c in run_["answers"][q["id"]]["citations"]]} for q in spec["questions"]]
    RESULTS.write_text(json.dumps({"model": run_["model"], "judge": "claude", "summary": summary, "answers": answers},
                                  indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "sheet", "score"))
    parser.add_argument("marks", nargs="?")
    args = parser.parse_args()
    if args.command == "score":
        if not args.marks:
            parser.error("score needs the file with the marks")
        score(args.marks)
    else:
        {"run": run, "sheet": sheet}[args.command]()


if __name__ == "__main__":
    main()
