# Research RAG

A local-first research literature retrieval system for discovering, organizing, and querying scientific papers.

The pipeline combines academic paper acquisition, PDF extraction, hierarchical classification, local vector indexing, and retrieval-augmented question answering with paper references.

The initial taxonomy focuses on quantum radar and quantum sensing, but the classification structure can be adapted to other research areas.

## Architecture

```mermaid
flowchart TD
    A[Academic Sources] --> B[Paper Acquisition]
    B --> C[PDF Extraction]
    C --> D[Hierarchical Classification]
    D --> E[Local Indexing]
    E --> F[Hybrid Retrieval]
    F --> G[Answer Generation]
    G --> H[Paper References]

    E --- I[(Qdrant)]
    F --- J[Vector Search + BM25]
    G --- K[Local Ollama Model]
```

## Main Features

- **Literature acquisition:** searches configured academic sources and downloads research papers.
- **PDF processing:** extracts paper text and metadata, with optional OCR and GROBID support.
- **Hierarchical classification:** organizes papers into fields, subfields, and sub-subfields using a dynamically developed taxonomy.
- **Local vector storage:** indexes extracted research material using Qdrant and local embeddings.
- **Hybrid retrieval:** combines semantic vector search and BM25 keyword retrieval, with Reciprocal Rank Fusion.
- **Question answering:** generates answers from retrieved research material and provides associated paper references.
- **Multi-turn interaction:** supports follow-up questions through the CLI chat interface.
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
| PDF extraction | PyMuPDF |
| Optional OCR | Tesseract |
| Optional metadata extraction | GROBID |

## Requirements

- Python 3.11
- [Ollama](https://ollama.com)
- A locally available LLM compatible with the configured Ollama model
- The `nomic-embed-text` embedding model
- Optional: Semantic Scholar API key, Tesseract OCR, and GROBID

Pull the embedding model:

```bash
ollama pull nomic-embed-text
```

Make sure your chosen local LLM is available in Ollama. The default configured model name is `research`; if your model has a different name, configure `OLLAMA_LLM_MODEL` accordingly.

## Installation

Clone the repository:

```bash
git clone [https://github.com/yusufberatates/research-rag.git](https://github.com/yusufberatates/research-rag.git)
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

- An allowlist of permitted academic domains.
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

## Development

This project is under active development. Its purpose is to explore research literature acquisition, organization, and retrieval through a locally operated RAG pipeline.

## License

No license is currently specified. Contact the repository owner before reusing or redistributing the code.
