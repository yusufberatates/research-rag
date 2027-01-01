"""Does the relevance threshold tell questions the library can answer from others?

    python evaluation/threshold.py

Asks every question in questions_threshold.json, notes the similarity of the best
chunk in the library, and counts the mistakes at each threshold. Needs Ollama with
the embedding model only. Use the project's .venv and close the web interface first.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
HERE = ROOT / "evaluation"
ANSWERABLE = ("in_library", "keywords", "turkish")
THRESHOLDS = (0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7)


def mistakes(scores: dict[str, list[float]], threshold: float) -> dict[str, int]:
    """Per group: answerable questions refused, or other questions let through."""
    return {group: sum((s < threshold) == (group in ANSWERABLE) for s in values) for group, values in scores.items()}


def main() -> None:
    from research_rag.indexing import get_index
    from research_rag.library import use_library
    from research_rag.storage import write_json

    questions = json.loads((HERE / "questions_threshold.json").read_text(encoding="utf-8"))
    results: dict = {}
    for round_name in ("first", "recheck"):
        for slug, groups in questions[round_name].items():
            with use_library(slug):
                search = get_index().as_retriever(similarity_top_k=1).retrieve
                scores = {g: {q: round(search(q)[0].score, 3) for q in qs} for g, qs in groups.items()}
            values = {g: list(s.values()) for g, s in scores.items()}
            table = {str(t): mistakes(values, t) for t in THRESHOLDS}
            results.setdefault(round_name, {})[slug] = {"mistakes": table, "scores": scores}
            print(f"\n{round_name}, {slug}: " + ", ".join(
                f"{g} {len(v)} ({min(v):.2f} to {max(v):.2f})" for g, v in values.items()))
            for t, row in table.items():
                print(f"  {t:5} mistakes: {row}")
    write_json(HERE / "results_threshold.json", results)


if __name__ == "__main__":
    main()
