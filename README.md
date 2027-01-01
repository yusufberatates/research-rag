# Research RAG

[![Tests](https://github.com/yusufberatates/research-rag/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/yusufberatates/research-rag/actions/workflows/tests.yml)

Finds papers in your own research library and answers questions about them with citations. The
AI models run on your own computer, without a cloud service.

It downloads papers from academic sources, sorts them into a tree of topics, and offers two
functions: **Find papers** returns a ranked reading list, **Ask a question** writes an answer
with numbered sources. The example library covers quantum radar and quantum sensing; other
fields can have their own library.

**Main result so far:** sending each question down the topic tree did not rank papers better
than plain vector search. After that test the ranking of Find papers was changed, and its
score on 20 new questions rose from 0.63 to 0.87 (nDCG, 1 is perfect).
[Details and limits](#does-the-topic-tree-help)

[Quick start](#quick-start) · [Guide](docs/guide.md) · [Experiments](evaluation/README.md)

## Architecture

![Architecture: papers pass a relevance gate, a guarded download, text extraction, classification and embedding; questions are routed down the taxonomy, combined with vector and keyword search, and answered with numbered citations](docs/images/architecture.svg)

A small local model cannot read hundreds of papers for every question. Each node of the
taxonomy therefore has a short description, and the model compares the question with those
descriptions level by level until it reaches a narrow topic. Two searches that ignore the
taxonomy run alongside, so a paper filed in the wrong branch can still be found.

## A Real Question, Step by Step

Recorded output from the example library. The same question went to both functions, and each
runs its own search, so the sources of the answer say nothing about the quality of the list.

![Trace of one question in two parts. A, Find papers: the branch chosen at each level, the best hits of each of the three searches, and the merged list. B, Ask a question: the generated answer beside its numbered sources](docs/images/query_trace.svg)

- **A. Find papers:** all 8 papers are on topic, as judged by Claude, an AI model. Two are
  versions of the same work. The model chose a wrong final topic on the way, but the search of
  the whole library outweighed it.
- **B. Ask a question:** all 6 sources are about Rydberg sensors, but the answer has two slips.
  Use an answer as a guide to the cited papers and check claims there.

[What went wrong, in detail](docs/example.md)

## Does the Topic Tree Help?

Not for ranking papers. In the first experiment five searches answered the same 30 questions.
Two judges marked every paper without being shown which search found it: the author, helped by
an AI tool, and Claude, an AI model.

![Ranking quality of five searches by two judges: vector only is highest for both, the old Find papers search and the tree alone are lower](docs/images/evaluation.svg)

Plain vector search was best for both judges. The final topic the model chose held only 27% of
the relevant papers (author's marks). Find papers was then changed to rank whole papers, count
vector search double and always fill its 8 places. Old and new were compared on 20 new
questions, with Claude as the only judge:

| Method | nDCG (1 is perfect) |
|---|---|
| New ranking without the tree | 0.89 |
| **Find papers, new** | **0.87** |
| Vector only | 0.86 |
| Find papers, old | 0.63 |

- **Clearly better than the old version:** higher on 16 of 20 questions, lower on 4.
- **Not shown to beat plain vector search.** The top three are too close to tell apart.
- **Not yet checked:** no marks were made by a person alone, and the written answers have not
  been evaluated.

The tree remains useful for browsing. Method, limits and all numbers:
[`evaluation/`](evaluation/README.md).

## Web Interface

| Find papers | Ask a question |
|---|---|
| ![Find papers: the route through the taxonomy and a ranked paper list](docs/images/ui_find.png) | ![Ask a question: an answer with numbered citations and its sources](docs/images/ui_ask.png) |

Both screenshots use `qwen2.5:7b`. Checked against its papers, the answer on the right is sound
apart from one omission: exciting atoms to a Rydberg state takes a second (coupling) laser
besides the probe laser.

## Quick Start

You need Python 3.11 and [Ollama](https://ollama.com), running. The language model is a 4.7 GB
download and uses about 5.5 GB of memory; no graphics card is needed.
[Smaller model](docs/guide.md#choosing-the-language-model)

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:7b
ollama cp qwen2.5:7b research      # the name the project looks for

git clone https://github.com/yusufberatates/research-rag.git
cd research-rag
python -m venv .venv
```

Install the packages with `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` on
Windows, or `.venv/bin/python -m pip install -r requirements.txt` on Linux and macOS. Then:

```bash
python main.py healthcheck                                            # is the model ready?
python main.py pipeline "quantum illumination" --max-results 8 --gate # fetch and sort papers
python main.py query "What is quantum illumination?"                  # ask
python main.py ui                                                     # http://127.0.0.1:8501
```

`main.py` uses the project's `.venv` by itself. The web interface can be reached from your own
computer only. The [guide](docs/guide.md) covers every command, settings and common problems.

## The Example Corpus

![Corpus: number of papers, pages, subfields and topics, with papers per main field and per publication year](docs/images/corpus.svg)

The papers themselves are not in this repository. Two main fields are still empty because
the model filed their papers under other fields. `docs/make_figures.py` redraws the
diagrams and charts from your own data.

## How It Is Built

| Part | Technology |
|---|---|
| Language model and embeddings | Ollama |
| Search | Qdrant (vectors), BM25 (keywords), merged with reciprocal rank fusion |
| Reading PDFs | PyMuPDF; optional Tesseract (scans) and GROBID (metadata) |
| Paper sources | arXiv and Semantic Scholar, optionally following citations |
| Web interface | Streamlit |

Internet access is needed only to fetch papers. Downloads come only from a list of permitted
academic sites and must be real PDFs under a size limit; each file is logged with a checksum
([security model](docs/guide.md#security-model)). Papers and all generated data stay in `data/`
and are not part of this repository.

## Limits

- Sorting and answers depend on the local model. It files some papers under the wrong topic.
- Text from scanned or unusual PDFs can be poor.
- Ask in English. In a small test, most Turkish questions were refused although the library
  had the papers.
- Semantic Scholar may limit how fast papers can be searched.

## Tests

GitHub runs the tests on every change. To run them yourself, use the Python of the virtual
environment:

```bash
python -m pip install pytest
python -m pytest tests
```

They need neither Ollama nor the internet, and never touch `data/`.

## License

[MIT](LICENSE). The license covers the code, not the papers you download with it.
