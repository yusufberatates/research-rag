# Retrieval experiment

Does descending the topic tree find better papers than plain search?

**Result:** no. Plain vector search ranked papers better than the tree, and better than the
app's Find papers at that time, which merged the tree with two other searches. Both sets of
marks show that. Find papers was then changed, and the new version did better on new questions:
see [the follow-up](#follow-up-a-better-ranking-for-find-papers). Everything before that
section describes the first experiment and the old Find papers.

**Who judged:** the author with the help of an AI tool ("author" below), and Claude, an AI
model. No set of marks was made by a person alone.

## Results

Means over 30 questions. Each cell shows author / Claude.

| Method | nDCG | Precision | Recall |
|---|---|---|---|
| Vector only | 0.85 / 0.79 | 0.95 / 0.79 | 0.55 / 0.64 |
| Vector + keywords, no tree | 0.83 / 0.76 | 0.94 / 0.78 | 0.54 / 0.63 |
| Keywords only | 0.75 / 0.60 | 0.86 / 0.59 | 0.50 / 0.46 |
| Find papers (tree + both) | 0.69 / 0.61 | 0.72 / 0.58 | 0.41 / 0.46 |
| Tree only | 0.68 / 0.61 | 0.78 / 0.62 | 0.44 / 0.48 |

Difference in nDCG between Find papers and each other method, with 95% intervals. Below zero
means Find papers is worse.

| Compared with | Author | Claude |
|---|---|---|
| Vector only | −0.16 (−0.22 to −0.10) | −0.18 (−0.25 to −0.10) |
| Vector + keywords, no tree | −0.14 (−0.19 to −0.09) | −0.15 (−0.20 to −0.09) |
| Keywords only | −0.06 (−0.11 to −0.01) | +0.01 (−0.05 to +0.08) |
| Tree only | +0.01 (−0.08 to +0.11) | +0.00 (−0.09 to +0.10) |

How much of the relevant work sits under the branch the model chose:

| Level | Holds at least one relevant paper | Share of the relevant papers |
|---|---|---|
| Main field | 100% / 100% | 72% / 75% |
| Subfield | 93% / 90% | 50% / 53% |
| Topic | 83% / 73% | 27% / 29% |

- The model never picked a main field without a relevant paper, but each further step cuts
  away many relevant papers.
- Tree only and Find papers cannot be told apart. The results do not show that Find papers
  beats its weakest part.
- Adding keywords to vector search did not help here.

### Check added after seeing the scores

Find papers returned 6.5 papers on average, not 8, and empty places cost it nDCG. Every
method but the tree alone fills at least 4 places. nDCG of those 4 places, with 95% intervals
of the difference:

| | Find papers | Other method | Difference |
|---|---|---|---|
| Vector only, author | 0.78 | 0.86 | −0.14 to −0.03 |
| Vector only, Claude | 0.64 | 0.78 | −0.21 to −0.07 |
| Vector + keywords, author | 0.78 | 0.83 | −0.12 to −0.00 |
| Vector + keywords, Claude | 0.64 | 0.71 | −0.14 to +0.01 |

Short lists explain part of the gap to vector search, not all of it. The gap to vector +
keywords is no longer clear.

### How far the judges agree

The same mark for 64% of 504 papers, the same side of relevant or not for 78%, and a
weighted kappa of 0.57, which is moderate. Claude was stricter: it marked 185 papers as not
relevant, the author 74. They differ on single papers and on how good keyword search is, but
not on the main result.

## Design

- **Questions:** 30, covering all seven main fields ([`questions.json`](questions.json)).
  Claude wrote them from the topic and title lists. They were committed before any search was
  run on them.
- **Corpus:** the example library, 537 papers. **Model** choosing the branch: `qwen2.5:7b`.
- **Compared:** five searches, each returning up to 8 different papers.

| Method | What it does |
|---|---|
| Tree only | the model picks a branch, vector search inside it |
| Vector only | vector search over all papers |
| Keywords only | BM25 over titles, abstracts and summaries |
| Vector + keywords | the two above merged by rank, no tree |
| Find papers | what the app did then: tree, vector and keywords merged |

- **Marks:** every paper that any method returned was marked relevant, partly relevant or not
  relevant. Neither judge was shown which method found a paper or how high it was ranked.
  - **Author:** the repository's author, helped by an AI tool. The sheet gave title, year and
    abstract in random order.
  - **Claude:** the AI model that also wrote the questions and this code. It read titles and
    the first 330 characters of each abstract, in another random order. It had seen the
    author's marks as numbered lists, without titles, before marking.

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

- AI took part in both sets of marks, so their agreement does not show that a person would
  agree. Marks made by a person alone, even for some of the questions, would test that.
- One of the judges, Claude, also built the experiment.
- One corpus and one model. The questions come from the corpus's own topics, so
  they say little about questions it cannot answer.
- Relevance is judged from abstracts, not full papers.
- This measures the paper list, not the written answers. Those use the tree too.

## Run it

Close the web interface first and use the project's `.venv`.

```
python evaluation/evaluate.py run
python evaluation/evaluate.py sheet
python evaluation/evaluate.py score author_with_ai=marks_1.txt claude=marks_2.txt
```

## Follow-up: a better ranking for Find papers

Fixed before the new ranking was built or run on the new questions:

- **Change:** each search makes a list of different papers. Vector search counts fully, the
  tree and the keywords half, and all 8 places are filled. These weights scored best among 20
  combinations on the first 30 questions, so those questions cannot be used to test them.
- **Test:** the 20 new questions in [`questions_followup.json`](questions_followup.json).
- **Main comparison:** nDCG of the new against the old Find papers. Vector only, and the new
  ranking without the tree, are run as well.
- **Judge:** Claude (AI), not shown which version found a paper.

### Follow-up results

The new Find papers ranked better than the old one. It is about level with plain vector
search, and the tree did not help it. Means over 20 questions:

| Method | nDCG | Precision | Recall | New Find papers minus this, nDCG (95% interval) |
|---|---|---|---|---|
| New ranking without the tree | 0.89 | 0.56 | 0.86 | −0.02 (−0.07 to +0.02) |
| **Find papers, new** | 0.87 | 0.56 | 0.87 | |
| Vector only | 0.86 | 0.56 | 0.86 | +0.01 (−0.06 to +0.07) |
| Find papers, old | 0.63 | 0.47 | 0.72 | +0.24 (+0.12 to +0.35) |

- **Against the old version:** better on 16 questions, worse on 4. In the top 4 places alone
  nDCG rose from 0.50 to 0.80, so filling all 8 places is not the only reason.
- **Against vector only:** better on 10, equal on 2, worse on 8. In the top 4 places it scored
  lower, 0.80 against 0.84, also within chance.
- **Against the same ranking without the tree:** better on 4, equal on 9, worse on 7.
- **Route:** the chosen main field held a relevant paper for 65% of the questions, the final
  topic for 30%. In the first experiment these were 100% and 73% by Claude's marks. Some
  questions here are narrower, with few relevant papers in the corpus.

Limits of this test:

- Claude was the only judge. It also wrote the questions and the new ranking, and it knew
  what result would be good news. No person has checked these marks.
- 20 questions can show the large gap to the old version, but not small differences.
- Recall counts only papers that one of these four searches found.

All numbers and marks are in [`results_followup.json`](results_followup.json). To repeat it,
add `--followup` to `run` and `score`.

## The relevance threshold

When the best chunk in the library is less similar to the question than a threshold, Ask
refuses to answer and Find papers warns about weak matches. The threshold was 0.30, chosen
without a test. It never refused anything here, so it is now 0.60.

A first set of questions suggested 0.60. A second set, written and committed before any search
was run on it, checked that value. Mistakes in the second set:

| Threshold | English questions refused wrongly (of 32) | Turkish questions refused wrongly (of 8) | Missing subjects let through (of 60) |
|---|---|---|---|
| 0.30 (before) | 0 | 0 | 60 |
| 0.50 | 0 | 3 | 22 |
| 0.55 | 0 | 5 | 5 |
| **0.60 (now)** | 0 | 6 | 2 |
| 0.65 | 1 | 7 | 0 |
| 0.70 | 4 | 7 | 0 |

In the first set, 0.60 refused none of 69 English questions wrongly and let 7 of 55 searches
on missing subjects through.

- **Other languages:** the embedding model is made for English, so Turkish questions score
  low even when the library has the papers. The refusal suggests asking in English.
- **Libraries:** the value fits both the quantum library (537 papers) and the optics library
  (5 papers).

Limits of this test:

- Claude wrote all questions, and no person has checked them. "Missing" means that the
  subject is not one the library covers; a few papers may mention it in passing.
- The 60 searches on missing subjects are 30 questions, each asked in both libraries. The
  second set has no questions that the optics library can answer.
- It measures whether a question is refused, not whether an answer is right.
- The value holds for `nomic-embed-text` and the default way of cutting papers into chunks.
  After changing either, measure again with `python evaluation/threshold.py`. This needs only
  the embedding model.

All scores are in [`results_threshold.json`](results_threshold.json).
