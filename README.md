# Yojana Sahayak

A retrieval-augmented question-answering pipeline over official guidelines for Indian
government schemes. You can ask in English, Hindi or Hinglish. Answers are in English,
every factual sentence is cited to a passage of an official document, and the pipeline
abstains when the documents don't cover the question.

> **Status:** a developer pipeline with command-line tools and a local chat CLI. There is
> no bot or public API yet; the FastAPI app only serves `/health`.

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

**Eligibility engine** (`app/eligibility/`, rules in `data/rules/`), offline and separate
from the question answering above:

- Rules are written by hand as JSON: nested all / any / not over conditions on a registry
  of typed attributes. No LLM writes or evaluates them. Each rule carries its clause, page
  and exact quote.
- Three-valued (Kleene) logic: every condition is met, not met or unknown, and a definite
  verdict never depends on an unknown. Only answers that could still change the verdict are
  asked for.
- **Where the sources are silent, ambiguous or conflict, the result is unknown, never "not
  eligible".** Such points are explicit rules that can hold a verdict open but never decide
  it.
- A person reviewed every rule in a one-page table per scheme
  ([PM-KISAN](data/rules/review/pm_kisan.md), [PMAY-U 2.0](data/rules/review/pmay_u.md),
  [PMAY-G](data/rules/review/pmay_g.md)). A fingerprint of each approved rule is stored; if
  a rule, its sources, its attribute or the way rules are combined changes, it counts as
  unreviewed and becomes unknown.
- A result gives the verdict, the clause and page of each condition, why anything is
  unknown, and the staleness notice of the document. Answers are never stored, logged or
  printed.

| Scheme | Rules | of which can only give "unknown" | Possible verdicts |
|---|---:|---:|---|
| PM-KISAN | 20 | 8 | likely eligible, likely not eligible, unknown |
| PMAY-U 2.0 (BLC, AHP and ISS separately; rental housing not covered) | 26 | 8 | likely eligible, likely not eligible, unknown |
| PMAY-G | 23 | 11 | likely excluded, unknown; never "eligible", because the indexed document lists exclusions only |

Limits: the same author wrote the rules and their tests, so the review of the tables is the
only independent check that a clause was read correctly. The PM-KISAN guidelines date from
2020 and their 5-year window has ended. The follow-up questions are drafts, in English only.

**Conversation** (`app/agent/`), a LangGraph graph behind a local chat CLI:

- A router (`openai/gpt-oss-120b` on Groq, low reasoning, strict JSON) labels each new
  message `info`, `eligibility` or `out_of_scope`. Info questions go to the answer pipeline
  above, eligibility questions to the engine, and anything else gets a short refusal. Code,
  not the model, works out which scheme to check and asks when it is unclear.
- Answers to the eligibility questions (y/n, an option number, a State, an amount) are
  parsed by code only and are never sent to the LLM. A check asks at most 20 questions.
- Sessions are kept in memory only and expire after 30 minutes without a message.
  Commands: `/start`, `/reset` (forget the conversation), `/cancel` (stop a check and show
  the result so far).

On the 119-message dev routing set, router_v2 refused no in-scope question and reached
95.0% acceptable agreement. v2 was revised against this same set, so the figure is
optimistic. Details in [eval/ROUTING.md](eval/ROUTING.md).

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
- **Held-out test set:** 40 questions, kept outside the repository and never used for
  tuning. The runner reads it only after an explicit confirmation. It has been run twice,
  for retrieval only: plain dense and dense + reranker, both chosen before either run.
- **Scoring contract** (`eval/SCORING.md`) and **pre-registered failure hypotheses**
  (`eval/HYPOTHESES.md`), both changed only by dated amendments.
- **LLM judge** (`eval/run_judge.py`): `openai/gpt-oss-20b` labels each answer's key
  facts, forbidden content and the support of each cited passage; code turns the labels
  into the metrics. Prompts, schemas and settings are frozen and pinned by hash in the
  tests.
- **Human spot-check helper** (`scripts/judge_spot_check.py`): blind labelling of a
  reproducible sample, so judge agreement can be measured before the judge's figures are
  trusted.

## Results

Dev and test figures are labelled. The test set has been used for retrieval only, so the
answer and judge figures below are dev only.

**Retrieval on the dev and test sets** (`--retrieval-only`; 78 dev and 34 test questions
with gold passages). Dense is the default; the reranker is an option.

| Metric | Questions (dev / test) | Dev: dense | Dev: dense + reranker | Test: dense | Test: dense + reranker |
|---|---|---:|---:|---:|---:|
| **Recall@5** | All (78 / 34) | **84.0%** | **91.7%** | **83.3%** | **89.2%** |
| | English (63 / 27) | 91.3% | 96.0% | 86.4% | 90.1% |
| | Hindi, Devanagari (5 / 3) | 100.0% | 100.0% | 100.0% | 100.0% |
| | Romanised Hindi (5 / 2), *directional* | 40.0% | 60.0% | 0.0% | 100.0% |
| | Hinglish (5 / 2), *directional* | 20.0% | 60.0% | 100.0% | 50.0% |
| **MRR@10** | All (78 / 34) | **0.742** | **0.845** | **0.729** | **0.847** |
| | English (63 / 27) | 0.787 | 0.917 | 0.791 | 0.899 |
| | Hindi, Devanagari (5 / 3) | 1.000 | 0.900 | 0.733 | 0.833 |
| | Romanised Hindi (5 / 2), *directional* | 0.429 | 0.392 | 0.000 | 0.750 |
| | Hinglish (5 / 2), *directional* | 0.229 | 0.340 | 0.600 | 0.250 |
| **Gold passage reached the LLM** | All (78 / 34) | **91.0%** | **94.9%** | **91.2%** | **97.1%** |
| | English (63 / 27) | 96.8% | 98.4% | 96.3% | 100.0% |
| | Hindi, Devanagari (5 / 3) | 100.0% | 100.0% | 100.0% | 100.0% |
| | Romanised Hindi (5 / 2), *directional* | 60.0% | 80.0% | 0.0% | 100.0% |
| | Hinglish (5 / 2), *directional* | 40.0% | 60.0% | 100.0% | 50.0% |

| Recall@5 by scheme (dev / test questions) | Dev: dense | Dev: dense + reranker | Test: dense | Test: dense + reranker |
|---|---:|---:|---:|---:|
| PM-KISAN (26 / 11) | 88.5% | 90.4% | 93.9% | 84.8% |
| PMAY-G (22 / 11) | 75.0% | 88.6% | 66.7% | 75.8% |
| PMAY-U 2.0 (35 / 14) | 81.4% | 91.4% | 81.0% | 95.2% |

A question about several schemes counts under each of them.

- Romanised Hindi and Hinglish are **directional only**: they are too small to decide
  anything, and the rule for choosing a variant leaves them out. English and Hindi decide,
  although Hindi is small too.
- The test set points the same way as the dev set, but the evidence is thin. The net
  top-5 gain is two of 34 test questions: English +1, Hindi 0, romanised Hindi +2,
  Hinglish -1. On English and Hindi alone it is one of 30, and the questions whose gold
  passage reached the LLM went from 29 to 30.
- No dev question's Recall@5 fell with dense + reranker. On the test set a Hinglish question
  dropped out of the top 5, and PM-KISAN fell by one question overall.
- Dense + reranker was chosen for the test before either test run. On the English and Hindi
  dev questions it ties with hybrid + reranker, and it is the simpler of the two. The
  original rule broke such a tie by median latency, which would have picked hybrid +
  reranker. For runs that rerank the same number of candidates that gap is timing noise, so
  the step was set aside after the dev results and before the test runs.

**Retrieval options on the dev set**, compared with the dense baseline over the same 78
questions (each option was run once):

| Variant | Recall@5 | MRR@10 | Gold passage reached the LLM | Recall@5 up / down (questions) | Median retrieval time |
|---|---:|---:|---:|---:|---:|
| Dense (default) | 84.0% | 0.742 | 91.0% | – | 0.6 s |
| Hybrid | 77.6% | 0.664 | 88.5% | 4 / 8 | 0.6 s |
| Dense + reranker | 91.7% | 0.845 | 94.9% | 7 / 0 | 82 s |
| Hybrid + reranker | 94.2% | 0.862 | 96.2% | 9 / 0 | 75 s |

- Hybrid + reranker beats dense + reranker in Recall@5 on two questions, both in the
  5-question romanised Hindi and Hinglish groups. On English and Hindi both raise Recall@5
  on the same four questions and lower it on none, so the dev set does not separate them
  there.
- Reranking improves retrieval but takes over a minute per question on the CPU used here,
  so it is not usable interactively; hybrid without reranking was worse than dense.
- Up to 20 candidates are reranked per scheme searched. Median times are over all 89
  questions, without one that stalled for ten hours in the dense + reranker run (probably
  machine sleep).

**Answers** (dev set, full run over all 89 questions): 77 answered, 12 abstained. Of the 9
questions that should get no answer, 8 did.

**LLM judge** (dev set, one run over those answers). These figures are **LLM judge only, not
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

**Known failure patterns** found on the dev set:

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

Check eligibility (offline; no model, index or network):

```powershell
uv run python scripts/check_eligibility.py pm_kisan                # asks questions one by one
uv run python scripts/check_eligibility.py pmay_u --path blc       # one way to qualify
uv run python scripts/check_eligibility.py pmay_g --answers me.json --all
uv run python scripts/check_eligibility.py pm_kisan --questions    # attributes for an answers file
```

Chat in the terminal (calls Groq for routing and answers; nothing is written to disk):

```powershell
uv run python scripts/chat.py                               # type messages; /quit to end
uv run python scripts/chat.py --script eval/chat_smoke.txt  # one message per line
```

Maintain the rules:

```powershell
uv run python -m app.eligibility.source_check          # quotes, clauses and pages against the PDFs
uv run python -m app.eligibility.review_table          # regenerate the review tables
uv run python -m app.eligibility.review_lock pm_kisan --reviewed-on <DATE>   # after a review
```

Evaluate (run folders are written to `eval/reports/` and are not committed):

```powershell
uv run python -m eval.run_eval --retrieval-only          # retrieval metrics, no LLM
uv run python -m eval.run_eval                           # full answers (calls Groq)
uv run python -m eval.run_judge --answer-run <RUN_ID>    # LLM judge over an answer run
uv run python scripts/judge_spot_check.py <JUDGE_RUN_ID> --labeller <NAME>
uv run python -m eval.run_routing                        # chat router on the dev routing set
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
model replies. One check compares the eligibility rules with the real source PDFs; it is
skipped where they are not present.
