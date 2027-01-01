# research_rag guide

Setup, every command, configuration and troubleshooting. For an overview, see the
[README](../README.md).

## Step-by-step: from zero to first answer

Follow these in order. Steps 1–2 are one-time setup; after that you only repeat
steps 5–6. Run everything from the project folder (wherever you cloned it).

### Step 1 — Install Ollama and get the models (one-time)

Install [Ollama](https://ollama.com), then:

```powershell
ollama pull nomic-embed-text    # embeddings
ollama pull qwen2.5:7b          # the language model (4.7 GB)
ollama cp qwen2.5:7b research   # the name research_rag looks for by default
ollama list                     # confirm they appear
```

Optional: a smaller, faster model that `run_ui.ps1` uses for the web interface.

```powershell
ollama pull phi4-mini           # 2.5 GB
ollama cp phi4-mini research-small
```

See [Choosing the language model](#choosing-the-language-model) for alternatives.

Make sure Ollama is running (the desktop app, or `ollama serve` in a terminal).

### Step 2 — Create the virtual environment and install deps (one-time)

```powershell
cd path\to\research_rag
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

After this you just type `python main.py …` — `main.py` auto-targets `.venv`, so
you never have to activate it or remember the venv path.

### Step 3 — (Optional but recommended) add a Semantic Scholar key

Lets downloads/snowball run authenticated instead of keyless (fewer rate limits):

```powershell
notepad data\s2_api_key.txt     # paste the key on line 1, save
```

### Step 4 — Verify everything is wired up

```powershell
python main.py healthcheck
```

You want to see:

```
Ollama OK at http://localhost:11434; models present: research, nomic-embed-text.
Semantic Scholar key: detected (len 40); S2 calls will be authenticated.
```

(`Ollama OK` is required; if the key line says "NOT found" you can still proceed
keyless.)

### Step 5 — Build a corpus

Either fetch papers for a topic…

```powershell
python main.py pipeline "quantum illumination" --max-results 8 --gate
```

…or run the turnkey pilot that builds a whole tier-1 corpus (Windows):

```powershell
.\run_tier1_pilot.ps1 -Reset
```

### Step 6 — Ask questions (with citations)

```powershell
python main.py query "What is quantum illumination?"
```

The output is an answer with `[1]`, `[2]` markers, followed by the papers those
numbers refer to (title, authors, year, link). `python main.py chat` holds a
conversation with follow-up questions, and `python main.py ui` opens the web
interface.

### Step 7 — (Optional) keep importing + classifying until you stop it

```powershell
python main.py snowball --tier 3 --max-papers 0 --nightly
```

`--max-papers 0` = unlimited; it runs until the citation queue is exhausted or
you press **Ctrl+C** (which saves a checkpoint — re-run the same command to
resume). See **Corpus growth** below for details.

### Step 8 — Inspect what you've built

```powershell
python main.py pipeline_stats     # corpus size, tiers, tree shape, embedding status
python main.py taxonomy           # the field tree
```

---

## Prerequisites

- **Ollama** running locally, with an embedding model and a language model (Step 1).
- **Python 3.11** with the project's virtual environment (see Setup). The bare
  global Python on PATH does **not** have the dependencies — but you don't need
  to worry about that, see the note above.
- *(Optional)* **Tesseract OCR** on PATH — fallback for scanned PDFs. Without it,
  scanned pages just yield empty text instead of erroring.
- *(Optional)* A running **GROBID** service for higher‑quality metadata.
  Disabled by default; the extractor falls back to API/pymupdf metadata.

## Setup

```powershell
cd path\to\research_rag
py -3.11 -m venv .venv                 # create the venv (once)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

After this, just use `python main.py …` (it self‑targets the venv).

---

## Choosing the language model

`research` is only a name: any Ollama model can take that role. Either copy a model
to it as in Step 1, or name another model for the current session:

```powershell
$env:OLLAMA_LLM_MODEL = "phi4-mini"
```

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

Fetching classifies papers with the model the interface was started with, so start it
with `.\run_ui.ps1 -Model research` before you use the "Fetch papers" tab.

`OLLAMA_NUM_CTX` sets the context window. The default of 8192 tokens is enough for
every prompt used here; a larger one mainly costs memory.

---

## Semantic Scholar API key (optional, recommended)

A free key makes Semantic Scholar reliable; without it, downloads and the
citation **snowball** run keyless and hit frequent HTTP 429 rate limits.

Provide it **either** way — the env var takes precedence over the file:

```powershell
# A) environment variable (this session only):
$env:SEMANTIC_SCHOLAR_API_KEY = "<your key>"

# B) key file (session-independent; create it, run, delete when done):
notepad data\s2_api_key.txt        # paste the key on line 1, save
```

Confirm it's actually loaded (never prints the key):

```powershell
python main.py healthcheck          # -> "Semantic Scholar key: detected (len N)"
```

> Note: the `/paper/search` endpoint is rate‑limited hard by Semantic Scholar
> and may 429 in bursts **even with a valid key** — that's expected and is
> retried automatically. Retry log lines are tagged `[keyed|KEYLESS / search|refs]`
> so you can always tell whether your key was attached.

---

## Commands

Run `python main.py <command> --help` for full options.

### Core pipeline

| Command | What it does |
|---|---|
| `pipeline "<topic>" [--max-results N] [--gate] [--tier 1\|2\|3]` | download → extract → classify → index, in one go |
| `download "<topic>" [--query Q] [--max-results N] [--gate] [--tier N]` | search + security‑checked PDF download |
| `extract "<topic>"` | PDF text + metadata (pymupdf, OCR fallback) |
| `classify "<topic>"` | LLM summary + field/subfield/sub‑subfield assignment (run **before** `index`) |
| `index "<topic>"` | embed + add to the vector store (skips unclassified records with a warning) |
| `query "<question>"` | route → retrieve → answer **with citations** |
| `chat` | the same as a conversation; follow-up questions use the earlier turns |
| `ui [--port N]` | web interface: find papers, ask, fetch papers, browse the taxonomy |

`run_ui.ps1` starts the web interface on Windows, with `-Model <name>` to choose
the language model.

`--gate` LLM‑filters candidates against the taxonomy *before* downloading, so
off‑topic papers never get fetched. Prefer it over forcing `--tier` (let tier
derive from the assigned field).

### Libraries

| Command | What it does |
|---|---|
| `libraries` | list the libraries and how many papers each holds |
| `new_library --preset optics\|condensed_matter` | create a library from a preset |
| `--library <name> <command>` | run any command on that library (default: `quantum_radar`) |

The web interface can also create a library for any other subject.

The default library starts with seven fixed main fields: quantum illumination theory, microwave
quantum radar, Rydberg atomic receivers, quantum LiDAR, quantum detection theory, supporting
quantum optics, and critical assessment literature. Subfields and topics are added as papers are
classified. The Browse tab of the web interface shows them:

![Browse: the taxonomy with its descriptions and the papers filed in each topic](images/ui_browse.png)

### Corpus growth

| Command | What it does |
|---|---|
| `snowball [--tier N] [--max-papers N] [--refs N] [--dry-run] [--nightly]` | grow the corpus by following citations (LLM relevance‑judged), resumable |

`--nightly` adds checkpointing, daytime CPU throttling, file logging
(`data/logs/nightly.log`), and a completion notification — for unattended runs.

**Run it limitlessly** (import + classify until *you* stop it) with
`--max-papers 0` — no cap; it runs until the citation queue is exhausted or you
press **Ctrl+C** (which checkpoints; a plain re-run resumes). Pair it with
`--nightly` for that resumability, and use a broad `--tier` so it doesn't
converge quickly the way a narrow tier-1 frontier does:

```powershell
python main.py snowball --tier 3 --max-papers 0 --nightly
```

On a CPU-only machine expect ~3–4 min/paper, so a limitless run lasts days; set
`$env:NIGHTLY_CPU_TARGET = "1.0"` to disable the daytime throttle for full speed,
and set the S2 key first (a long keyless run will be 429-heavy).

### Inspection & maintenance

| Command | What it does |
|---|---|
| `healthcheck` | verify Ollama is reachable + models present, and report S2 key status |
| `taxonomy` | print the current field tree |
| `pipeline_stats` | corpus size, disk usage, tree shape, tiers, embedding status |
| `consolidate_taxonomy` | merge semantically redundant sibling nodes in the whole tree + re‑tag papers; can move many papers. Fetching only checks the topics it just created |
| `reclassify` | re‑classify the whole corpus from a fresh seed (destructive; slow) |
| `rebuild_taxonomy` | make the tree and the vector index agree with the classified records (repairs drift; no re‑embedding) |
| `reset_taxonomy` | overwrite the tree with the 7 seeded fields (destructive) |
| `reset_index` | drop the local Qdrant collection |

### Turnkey pilot (Windows)

`run_tier1_pilot.ps1` builds a ~300‑paper, relevance‑gated tier‑1 corpus end to
end (gated downloads → extract → classify → index → snowball → stats):

```powershell
.\run_tier1_pilot.ps1 -Reset      # first run: wipe taxonomy + index, then build
.\run_tier1_pilot.ps1             # resume after an interruption (dedup + checkpoints)
```

It runs an Ollama preflight first and aborts cleanly if the model backend is
down. Tee the output to a log: `... *>&1 | Tee-Object usermadelog.txt`.

---

## Configuration

Defaults live in `research_rag/config.py`; override via environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama endpoint |
| `OLLAMA_LLM_MODEL` | `research` | LLM for summary/classify/answer |
| `OLLAMA_NUM_CTX` | `8192` | context window requested for the LLM |
| `OLLAMA_MAX_TOKENS` | `1024` | longest reply; stops a small model that repeats itself endlessly |
| `EXCERPT_CHARS` | `1200` | how much of each retrieved chunk the LLM reads when answering; lower is faster |
| `MIN_RELEVANCE_SCORE` | `0.60` | below this similarity Ask refuses and Find papers warns; see [`evaluation/`](../evaluation/README.md#the-relevance-threshold) |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | embedding model |
| `OLLAMA_MAX_RETRIES` / `OLLAMA_BACKOFF_BASE` / `OLLAMA_BACKOFF_MAX` | `5` / `2.0` / `60.0` | retry transient Ollama 5xx / timeouts |
| `SEMANTIC_SCHOLAR_API_KEY` | *(unset)* | S2 key (or use `data/s2_api_key.txt`) |
| `S2_MAX_RETRIES` / `S2_BACKOFF_MAX` | `5` / `60.0` | S2 429/5xx backoff |
| `GROBID_ENABLED` / `GROBID_URL` | `0` / `http://localhost:8070` | optional GROBID metadata |
| `RESEARCH_RAG_NO_REEXEC` | *(unset)* | set to `1` to disable the venv auto‑re‑exec in `main.py` |

## Data layout

```
data/
  papers/<topic_slug>/raw/<paper_id>.pdf          # downloaded PDFs
  papers/<topic_slug>/raw/<paper_id>.meta.json    # API metadata sidecar
  papers/<topic_slug>/extracted/<paper_id>.json   # text + metadata + summary + field/subfield
  taxonomy/taxonomy.json                          # field/subfield descriptors (self-updating)
  vectorstore/qdrant/                             # local embedded Qdrant DB
  libraries/<name>/                               # settings, papers and taxonomy of each further library
  logs/downloads.jsonl                            # audit log: every download + SHA-256 checksum
  logs/nightly.log                                # snowball/nightly progress
```

## Security model

- **Domain whitelist** — every request for a paper or a search, and every
  redirect it leads to, is checked against `ALLOWED_DOMAINS` in
  `research_rag/config.py` first; anything else is refused. The list holds arXiv,
  Semantic Scholar, PubMed, INSPIRE‑HEP and DergiPark. Searches go to arXiv and
  Semantic Scholar only; the others are accepted as hosts of open‑access PDFs.
- **PDF‑only downloads** — saved only if `Content-Type: application/pdf` *and*
  the bytes start with `%PDF-`, streamed under a 100 MB cap.
- **Sandboxed extraction** — PDFs are only ever parsed as data by pymupdf, never
  executed or handed to an external viewer/shell, so malicious embedded
  JS/launch actions never run.
- **Audit log** — every saved file is SHA‑256 checksummed into
  `data/logs/downloads.jsonl` with its source URL and topic.

---

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest tests
```

The tests need neither Ollama nor the internet, and never touch `data/`.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: No module named 'fitz'` | You ran the bare global Python. `main.py` now auto‑re‑execs into `.venv`; if you disabled that, use `.\.venv\Scripts\python.exe main.py …`. |
| `Ollama is NOT reachable` | Ollama isn't running. Start it (`ollama serve` / desktop app); `python main.py healthcheck` confirms. |
| `Ollama is up but missing model(s)` | Install the model it names, or see [Choosing the language model](#choosing-the-language-model). |
| A paper is listed but routed questions never find it | The tree or index drifted from the records. Run `python main.py rebuild_taxonomy`. |
| 429 storms during download/snowball | Semantic Scholar rate limiting. Set a key (see above); `[keyed/search]` storms are normal S2 throttling and are retried. |
| `healthcheck` says key **NOT found** but you set a file | The file may be empty/BOM‑only (e.g. an empty paste). Re‑paste the key into `data\s2_api_key.txt` and re‑check; `detected (len N)` means it's loaded. |
| Run looks "frozen" in the Tee'd log | Output buffering; the pilot sets `PYTHONUNBUFFERED=1`. For live snowball progress watch `data\logs\nightly.log`. |
| Only one command at a time | Qdrant opens its data dir exclusively — don't run two `research_rag` commands against the same `data/vectorstore` simultaneously. |

## Known limitations

- Classification quality is bounded by the local model; occasional misroutes
  happen (e.g. LiDAR papers landing under detection/illumination). Clean up with
  `consolidate_taxonomy` and/or `reclassify`.
- Answer quality is bounded by the same model and has not been evaluated. The ranking
  of papers has: see [`evaluation/`](../evaluation/README.md).
- GROBID and OCR are optional/best‑effort; the pipeline degrades gracefully
  without them.
