# Retrieval experiment

Does descending the topic tree find better papers than plain search?

**Status:** the questions and the scoring rules are fixed. The papers have not been marked
yet, so there are no results.

## Design

- **Questions:** 30, covering all seven main fields ([`questions.json`](questions.json)).
  Claude wrote them from the topic and title lists. They were committed before any search was
  run on them.
- **Corpus:** the example library, 537 papers.
- **Compared:** five searches, each returning up to 8 different papers.

| Method | What it does |
|---|---|
| Tree only | the model picks a branch, vector search inside it |
| Vector only | vector search over all papers |
| Keywords only | BM25 over titles, abstracts and summaries |
| Vector + keywords | the two above merged by rank, no tree |
| Find papers | what the app does: tree, vector and keywords merged |

- **Marks:** one person marks every paper that any method returned as relevant, partly
  relevant or not relevant. The sheet shows title, year and abstract in random order. It does
  not show which method found a paper or how high it was ranked.

## Measures, fixed before marking

- **Precision:** share of the 8 places filled with a relevant or partly relevant paper. An
  empty place counts as a miss.
- **Recall:** share of the relevant papers found by any method. Papers that all methods
  missed are unknown, so true recall is lower.
- **nDCG:** whether the most relevant papers come first. This is the main measure.
- **Routing:** how often the chosen main field, subfield and topic hold a relevant paper, and
  what share of the relevant papers they hold.
- Differences between Find papers and the other methods come with a 95% bootstrap interval
  over the questions.

## Limits

- One judge, one corpus and one model. The questions come from the corpus's own topics, so
  they say little about questions it cannot answer.
- Relevance is judged from abstracts, not full papers.
- This measures the paper list, not the written answers.

## Run it

Close the web interface first and use the project's `.venv`.

```
python evaluation/evaluate.py run
python evaluation/evaluate.py sheet
python evaluation/evaluate.py score marks.txt
```
