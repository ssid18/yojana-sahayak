# Yojana Sahayak

A retrieval-augmented question-answering pipeline over official guidelines for Indian
government schemes. You can ask in English, Hindi or Hinglish. Answers are in English,
every factual sentence is cited to a passage of an official document, and the pipeline
abstains when the documents don't cover the question.

> **Status:** a developer pipeline with command-line tools. There is no chat interface,
> bot or public API yet; the FastAPI app only serves `/health`.

> **Disclaimer:** This is an independent informational tool, not an official government
> service. Always verify eligibility and application details on the official scheme portal.

## What it does

**Ingestion** (`ingestion/`), run once per document version:

- A hand-curated source list (`data/sources.csv`): official PDFs only, each approved
  before it is indexed. Downloads verify TLS and accept PDFs only; a file that can't be
  downloaded is registered by hand.
- Parsing with Docling, which keeps headings, tables (as Markdown) and page numbers;
  PyMuPDF is the fallback. OCR runs only for documents marked for it.
- A quality gate before indexing. Hard failures (page-count mismatch, empty or near-empty
  text, missing metadata, duplicate files, Hindi-only documents, …) are quarantined with a
  reason; softer problems are indexed and reported.
- Section-aware chunking: at most 400 tokens, no overlap, never across a heading. Tables
  are separate chunks, split only between rows with the header row repeated. Each chunk
  carries a `Scheme | Document | Section` header that is embedded with it.
- BGE-M3 embeddings (dense vector and sparse lexical weights from one pass, pinned model
  revision) stored in Qdrant (local embedded mode, or a server via `QDRANT_URL`).
- Version-aware indexing: a changed file (new SHA-256) becomes a new version; older
  versions are kept but marked not current, and a version becomes current only after all
  its chunks are written. Chunk IDs are deterministic, so re-running is safe.

**Answering** (`app/`):

- Dense retrieval over current chunks only. A question naming a scheme searches that
  scheme; otherwise each scheme is searched separately (top 3 each) and merged to 8
  passages, keeping at least one per scheme.
- Two retrieval options, both off by default (`RETRIEVAL_MODE=hybrid`,
  `RETRIEVAL_RERANK=true`): hybrid search (dense and BGE-M3 lexical search, fused with
  Reciprocal Rank Fusion) and a cross-encoder reranker (`BAAI/bge-reranker-v2-m3`,
  on CPU, weights via `python -m ingestion.run fetch-model --reranker`).
- Generation with `openai/gpt-oss-120b` on Groq, temperature 0, with a strict JSON schema:
  a list of sentences, each marked factual or not, with the chunk IDs it cites.
- Code checks every citation before an answer is shown: a factual sentence must cite a
  chunk that exists, was retrieved for this question and is the current version, and one
  sentence may cite only one scheme. On failure it retries once with the list of
  problems, then drops the failing sentences, then abstains if no factual sentence is left.
- Code, not the model, adds scheme labels ("PMAY-U: …"), source links with page numbers,
  and staleness notices for documents with known age problems.

## Indexed documents

| Scheme | Document |
|---|---|
| PM-KISAN | Revised Operational Guidelines (revised as on 29.03.2020) |
| PMAY-U (urban) | PMAY-U 2.0 Scheme Guidelines (September 2024) |
| PMAY-G (rural) | Guidelines for deletion of ineligible households identified during the Awaas+ 2024 survey (November 2025) |

306 chunks. PMAY-G and PMAY-U are separate schemes and are never mixed in one sentence.
Questions about schemes that are not indexed (for example PM-JAY) get an abstention.

## Evaluation

- **Dev set** (`eval/dev.jsonl`): 89 hand-written questions (73 English, 6 Hindi, 5
  romanised Hindi, 5 Hinglish), each with an expected behaviour (answer, abstain, correct
  a wrong premise, answer with a staleness warning, answer per scheme, …) and hand-labelled
  gold chunks.
- **Held-out test set:** kept outside the repository and never used for tuning. The
  runner reads it only after an explicit confirmation. It has not been run yet.
- **Scoring contract** (`eval/SCORING.md`) and **pre-registered failure hypotheses**
  (`eval/HYPOTHESES.md`), both changed only by dated amendments.
- **LLM judge** (`eval/run_judge.py`): `openai/gpt-oss-20b` labels each answer's key
  facts, forbidden content and the support of each cited passage; code turns the labels
  into the metrics. Prompts, schemas and settings are frozen and pinned by hash in the
  tests.
- **Human spot-check helper** (`scripts/judge_spot_check.py`): blind labelling of a
  reproducible sample, so judge agreement can be measured before the judge's figures are
  trusted.

## Results (dev set only)

All figures come from the dev set. The held-out test set has not been run.

**Retrieval, dense baseline** (`--retrieval-only`, 78 answerable questions with gold):

| Questions | n | Recall@5 | MRR@10 | Gold passage reached the LLM |
|---|---:|---:|---:|---:|
| All | 78 | **84.0%** | 0.742 | 91.0% |
| English | 63 | 91.3% | 0.787 | 96.8% |
| Hindi (Devanagari) | 5 | 100.0% | 1.000 | 100.0% |
| Romanised Hindi | 5 | 40.0% | 0.429 | 60.0% |
| Hinglish | 5 | 20.0% | 0.229 | 40.0% |

The language groups other than English have 5 questions each, so they are directional only.

**Retrieval options**, compared with that baseline over the same 78 questions (dense is the
default; each option was run once):

| Variant | Recall@5 | MRR@10 | Gold passage reached the LLM | Recall@5 up / down (questions) | Median retrieval time |
|---|---:|---:|---:|---:|---:|
| Dense (default) | 84.0% | 0.742 | 91.0% | – | 0.6 s |
| Hybrid | 77.6% | 0.664 | 88.5% | 4 / 8 | 0.6 s |
| Dense + reranker | 91.7% | 0.845 | 94.9% | 7 / 0 | 82 s |
| Hybrid + reranker | 94.2% | 0.862 | 96.2% | 9 / 0 | 75 s |

- Hybrid + reranker beats dense + reranker in Recall@5 on two questions, both in the
  5-question romanised Hindi and Hinglish groups. On English and Hindi the two improve the
  same four questions and make none worse, so the dev set does not separate them there.
- Reranking improves retrieval but takes over a minute per question on the CPU used here,
  so it is not usable interactively; hybrid without reranking was worse than dense.
- Up to 20 candidates are reranked per scheme searched. Median times are over all 89
  questions, without one that stalled for ten hours in the dense + reranker run (probably
  machine sleep).

**Answers** (full run over all 89 questions): 77 answered, 12 abstained. Of the 9
questions that should get no answer, 8 did.

**LLM judge** (one run over those answers). These figures are **LLM judge only, not
human-validated**: the human agreement check for this run was deferred
(`eval/SCORING.md` §10).

| Metric | Result |
|---|---|
| Behaviour pass | 73.3% (63/86) |
| Key facts present (strict / lenient) | 87.9% / 92.1% |
| Citation precision, sentence–citation pairs | 94.4% (170/180) |
| Factual sentences fully supported by their citations | 95.8% (161/168) |
| Forbidden content found (must-not-contain checks) | 5 of 29 |

The judge failed to label 1 of 77 answers; judging the same 5 answers twice gave
identical labels.

**Known failure patterns** found by the evaluation:

- Romanised Hindi and Hinglish retrieval is weak, including scheme names with typos
  ("pmay urbn", "awas yojna").
- PM-KISAN rules tied to a cut-off window that has ended are sometimes stated as current
  (2 of 6 such questions passed, LLM judge only).
- One question that should be refused was answered ("When will the next PM-KISAN
  instalment be released?").
- Answers covering several schemes at once pass 2 of 5 (LLM judge only).

## Setup

Requires [uv](https://docs.astral.sh/uv/); it installs Python 3.11 for the project if
needed.

```powershell
uv sync                      # create .venv and install dependencies
Copy-Item .env.example .env  # then set GROQ_API_KEY (needed for answers and the judge)
```

If you use Anaconda, uv may warn that `VIRTUAL_ENV` doesn't match `.venv`. The warning is
harmless: `uv run` always uses the project's `.venv`.

## Usage

Build the index (source PDFs are not in the repository):

```powershell
uv run python -m ingestion.run download        # one attempt per listed document
uv run python -m ingestion.run parse           # parse + quality gate; approved documents only
uv run python -m ingestion.run chunk           # dry run: chunks + report, nothing indexed
uv run python -m ingestion.run fetch-model     # BGE-M3 weights at the pinned revision
uv run python -m ingestion.run index           # embed + write Qdrant
uv run python -m ingestion.run verify          # read-only index checks
```

Ask a question:

```powershell
uv run python scripts/ask.py "What are the income limits under PMAY-U 2.0?"
uv run python scripts/ask.py -i                # interactive; the model loads once
```

Evaluate (run folders are written to `eval/reports/` and are not committed):

```powershell
uv run python -m eval.run_eval --retrieval-only          # retrieval metrics, no LLM
uv run python -m eval.run_eval                           # full answers (calls Groq)
uv run python -m eval.run_judge --answer-run <RUN_ID>    # LLM judge over an answer run
uv run python scripts/judge_spot_check.py <JUDGE_RUN_ID> --labeller <NAME>
```

Full and judge runs pace themselves to Groq's rate limits, stop cleanly at the daily
limit and continue with `--resume <RUN_ID>`. `--summarize <RUN_ID>` rebuilds a run's
summary byte for byte without calling a model.

The FastAPI app (health check only):

```powershell
uv run uvicorn app.main:create_app --factory --reload
# then open http://127.0.0.1:8000/health
```

## Tests and lint

```powershell
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

Tests never download documents, load embedding models or call external APIs: they use
generated PDFs about a fictional scheme, fake vectors, a temporary Qdrant folder and fake
model replies.
