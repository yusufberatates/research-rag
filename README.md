# Research RAG

[![Tests](https://github.com/yusufberatates/research-rag/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/yusufberatates/research-rag/actions/workflows/tests.yml)

A local-first research literature retrieval system for discovering, organizing, and querying scientific papers.

The pipeline combines academic paper acquisition, PDF extraction, hierarchical classification, local vector indexing, and retrieval-augmented question answering with paper references.

The initial taxonomy focuses on quantum radar and quantum sensing, but the classification structure can be adapted to other research areas.

## Architecture

![Architecture: papers pass a relevance gate, a guarded download, text extraction, classification and embedding; questions are routed down the taxonomy, combined with vector and keyword search, and answered with numbered citations](docs/images/architecture.svg)

A small local model cannot read hundreds of papers for every question. Each node of the
taxonomy therefore has a short description, and the model compares the question with those
descriptions level by level until it reaches a narrow topic. Two searches that ignore the
taxonomy run alongside, so a paper filed in the wrong branch can still be found.

## A Real Question, Step by Step

This is recorded output from the example corpus. The full record is in
[`docs/examples/query_trace.json`](docs/examples/query_trace.json).

The same question went to two separate functions. Each runs its own search:

- **A. Find papers** returns a ranked reading list. Here all 8 papers are on topic, as judged
  by Claude, an AI model. Two of them are versions of the same work.
- **B. Ask a question** writes an answer from the excerpts it retrieved. Here all 6 of its
  sources are about Rydberg sensors.

So the sources of the answer say nothing about the precision of the paper list, and one
question measures neither.

![Trace of one question in two parts. A, Find papers: the branch chosen at each level, the best hits of each of the three searches, and the merged list. B, Ask a question: the generated answer beside its numbered sources](docs/images/query_trace.svg)

**What went wrong in A.** The model chose the right main field but the wrong final topic,
"superconducting circuits". That topic holds three papers and none is about Rydberg sensors.
With the earlier ranking all three entered the list, one of them in first place. Now the
search of the whole corpus counts double, and they no longer make the top 8. The wrong turn
itself still happens.

**What to check in B.** The route behind the answer was not recorded, so this trace cannot
show whether it took the same wrong turn. The answer is shown exactly as the model wrote
it. Checked against the papers, it has two slips: "compact and portable" comes from source
[5], not [1], and reference waves offset in frequency are used in [1] to measure amplitude
and phase, not AM and FM. Treat an answer as a guide to the cited papers and check claims
there.

## Does the Topic Tree Help?

Not for ranking papers. Two experiments tested it.

**First experiment.** Five searches answered the same 30 questions, and two judges marked
every paper found without being shown which search found it. The judges were the author, helped
by an AI tool, and Claude, an AI model. No set of marks was made by a person alone.

![Ranking quality of five searches by two judges: vector only is highest for both, the old Find papers search and the tree alone are lower](docs/images/evaluation.svg)

Plain vector search was best for both judges. The branch the model chose was too narrow: its
final topic held only 27% of the relevant papers (author's marks).

**The fix.** Find papers now ranks whole papers, lets vector search count double, and always
fills its 8 places.

**Second experiment.** Old and new were compared on 20 new questions, written before the new
ranking was built. Claude was the only judge.

| Method | nDCG (1 is perfect) |
|---|---|
| New ranking without the tree | 0.89 |
| **Find papers, new** | **0.87** |
| Vector only | 0.86 |
| Find papers, old | 0.63 |

- **The new Find papers is clearly better than the old one:** higher on 16 of 20 questions,
  lower on 4.
- **It is not shown to beat plain vector search,** and leaving the tree out did no worse. These
  differences are too small to tell apart with 20 questions.

The tree remains useful for browsing. Written answers still use the old way of merging and
have not been evaluated. The method, limits and all numbers are in
[`evaluation/`](evaluation/README.md).

## Web Interface

| Find papers | Ask a question |
|---|---|
| ![Find papers: the route through the taxonomy and a ranked paper list](docs/images/ui_find.png) | ![Ask a question: an answer with numbered citations and its sources](docs/images/ui_ask.png) |

The screenshots and the example above use `qwen2.5:7b`. Checked against the cited papers, the answer on the
right is sound apart from one omission: exciting atoms to a Rydberg state takes a second
(coupling) laser besides the probe laser. Other answers contained larger mistakes, so check
the sources before relying on one.

![Browse: the taxonomy with its descriptions and the papers filed in each topic](docs/images/ui_browse.png)

Start it with `python main.py ui`, then open http://127.0.0.1:8501. It is reachable
from your own computer only.

## The Example Corpus

![Corpus: number of papers, pages, subfields and topics, with papers per main field and per publication year](docs/images/corpus.svg)

The papers themselves are not in this repository. Two main fields are still empty because
the model filed their papers under other fields. `docs/make_figures.py` redraws the
diagrams and charts from your own data.

## Main Features

- **Literature acquisition:** searches configured academic sources and downloads research papers.
- **PDF processing:** extracts paper text and metadata, with optional OCR and GROBID support.
- **Hierarchical classification:** organizes papers into fields, subfields, and sub-subfields using a dynamically developed taxonomy.
- **Local vector storage:** indexes extracted research material using Qdrant and local embeddings.
- **Hybrid retrieval:** combines semantic vector search and BM25 keyword retrieval, with Reciprocal Rank Fusion.
- **Question answering:** generates answers from retrieved research material and provides associated paper references.
- **Multi-turn interaction:** supports follow-up questions in the CLI chat and the web interface.
- **Separate libraries:** keeps each research area in its own library, with its own papers and taxonomy.
- **Corpus expansion:** citation-based snowball ingestion can discover additional relevant literature.

## Technology

| Component | Technology |
| --- | --- |
| Language | Python |
| LLM inference | Ollama |
| Embeddings | Ollama embeddings |
| Vector database | Qdrant |
| Keyword retrieval | BM25 |
| Retrieval fusion | Reciprocal Rank Fusion |
| Web interface | Streamlit |
| PDF extraction | PyMuPDF |
| Optional OCR | Tesseract |
| Optional metadata extraction | GROBID |

## Requirements

- Python 3.11
- [Ollama](https://ollama.com)
- A locally available LLM compatible with the configured Ollama model
- The `nomic-embed-text` embedding model
- Optional: Semantic Scholar API key, Tesseract OCR, and GROBID

Install the embedding model and a language model. `research` is the name the project looks
for by default:

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:7b
ollama cp qwen2.5:7b research
```

To use another model, set `OLLAMA_LLM_MODEL` to its name.

### Choosing a Model

Two models compared on a four-core laptop with 12 GB of memory and no
graphics card:

| | `qwen2.5:7b` | `phi4-mini` (3.8B) |
|---|---|---|
| Correct main field, 33 papers (two runs) | 25, 25 | 19, 15 |
| Correct keep/drop decision, 10 papers | 10 | 7 |
| Time to choose a main field | 17–18 s | 12 s |
| Time per written answer | 2–5.5 min | 1.5–2 min |
| Memory in use | 5.5 GB | 3.7 GB |

This is a small check with labels set by hand before each run, not a benchmark. Both
models often misfile review papers and microwave radar papers.

## Installation

Clone the repository:

```bash
git clone https://github.com/yusufberatates/research-rag.git
cd research-rag
```

Create a virtual environment:

```bash
python -m venv .venv
```

Install dependencies.

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux / macOS:

```bash
.venv/bin/python -m pip install -r requirements.txt
```

The entry point automatically uses the project's `.venv` when it exists.

## Getting Started

Check the local model connection:

```bash
python main.py healthcheck
```

Build a paper corpus for a research topic:

```bash
python main.py pipeline "quantum illumination" --max-results 8 --gate
```

Ask a question about the indexed papers:

```bash
python main.py query "What is quantum illumination?"
```

Start an interactive multi-turn session:

```bash
python main.py chat
```

Open the web interface at http://127.0.0.1:8501 (reachable from your own computer only):

```bash
python main.py ui
```

Inspect the corpus and its classification structure:

```bash
python main.py pipeline_stats
python main.py taxonomy
```

For additional options:

```bash
python main.py --help
python main.py pipeline --help
python main.py snowball --help
```

The [guide](docs/guide.md) explains every command, the configuration and common problems.

## Corpus Organization

The initial taxonomy contains seven manually seeded research fields covering:

- Quantum illumination theory
- Microwave quantum radar
- Rydberg atomic receivers
- Quantum LiDAR
- Quantum detection theory
- Supporting quantum optics
- Critical assessment literature

Subfields and sub-subfields are developed as papers are classified. The taxonomy also supports consolidation and reclassification as the corpus evolves.

## Local Processing and Data

The system uses local Ollama inference, local embeddings, and a local Qdrant database. No cloud-based LLM API is required by the configured inference pipeline.

Internet access is required for acquiring papers from supported academic sources.

Generated data is stored under `data/`, including:

- Downloaded PDF files
- Extracted paper records
- Classification metadata
- Taxonomy information
- Vector database files
- Download and processing logs

These files are generated locally and are not intended to be committed as part of the source code.

## Download Handling

The downloader includes several safeguards:

- An allowlist of permitted academic domains, checked again on every redirect.
- PDF content-type and file-signature validation.
- A maximum download size.
- SHA-256 checksums and source information in the download log.

These measures help control the acquisition pipeline; they do not guarantee the correctness or quality of every downloaded paper.

## Current Limitations

- Classification and answer quality depend on the selected local language model.
- PDF extraction quality varies with document structure and scan quality.
- Semantic Scholar may impose API rate limits.
- Optional OCR and GROBID functionality require separate setup.
- Retrieval quality and citation correctness still require systematic evaluation on a manually assessed research dataset.

## Tests

```bash
python -m pip install pytest
python -m pytest tests
```

Run these with the Python of the virtual environment. The tests need neither Ollama nor the
internet, and never touch `data/`.

## Development

This project is under active development. Its purpose is to explore research literature acquisition, organization, and retrieval through a locally operated RAG pipeline.

## License

[MIT](LICENSE). The license covers the code, not the papers you download with it.
