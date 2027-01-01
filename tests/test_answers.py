import json
import re

import pytest

from evaluation import answers


def test_sentences_keep_all_text_and_late_citations():
    text = "Light of 1.5 mW is used, e.g. by Lee et al. in a cavity. [1] It works [2, 3].\n\n1. **First.** Done [1]\nEnd."
    got = answers.sentences(text)
    assert got[0].endswith("[1]") and got[1] == "It works [2, 3]."
    assert re.sub(r"\s", "", "".join(got)) == re.sub(r"\s", "", text)


def test_sentences_keep_all_text_of_the_recorded_answer():
    trace = json.loads((answers.ROOT / "docs/examples/query_trace.json").read_text(encoding="utf-8"))
    text = trace["ask"]["answer"]
    assert re.sub(r"\s", "", "".join(answers.sentences(text))) == re.sub(r"\s", "", text)


def test_marks_must_cover_every_sentence():
    assert answers.parse_marks("a01 yes s-", {"a01": 2}) == {"a01": ("yes", "s-")}
    for bad in ("a01 yes s", "a01 maybe ss", "a01 yes sx", ""):
        with pytest.raises(ValueError):
            answers.parse_marks(bad, {"a01": 2})


def test_summary_counts_claims_and_missing_citations():
    questions = [{"id": "a01", "in_library": True}, {"id": "a02", "in_library": False}]
    texts = {"a01": "It works [1]. It is fast.", "a02": "The excerpts do not say."}
    got = answers.summarize(questions, texts, {"a01": ("yes", "sn"), "a02": ("no", "-")})
    assert got["in_library"]["claims"] == 2 and got["in_library"]["claims_without_citation"] == 1
    assert got["in_library"]["supported"] == 1 and got["not_in_library"]["claims"] == 0
