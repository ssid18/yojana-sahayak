"""Evaluation runner: retrieval-only mode (no LLM) and full mode (answers plus provisional
code-only checks; no judge).

    uv run python -m eval.run_eval --retrieval-only                      # every dev record
    uv run python -m eval.run_eval --retrieval-only --ids d031,d070      # or --limit 5
    uv run python -m eval.run_eval --retrieval-only --retrieval-mode hybrid --rerank
    uv run python -m eval.run_eval                                       # full mode (Groq)
    uv run python -m eval.run_eval --limit 5 --max-requests 12           # full-mode pilot
    uv run python -m eval.run_eval --resume <run_id>
    uv run python -m eval.run_eval --summarize <run_id>                  # no model, no index
    uv run python -m eval.run_eval --retrieval-only --split test --file <path> --out <dir>

For each record the pipeline's retrieval runs as the answer path runs it (the final set
given to the LLM, `retrieval_top_k` passages), and once more with top_k=10 for Recall@5 /
MRR@10, on one query embedding. Metric definitions: eval/metrics.py and eval/SCORING.md
§4. Full mode calls `answer_question` exactly as scripts/ask.py does (model, prompt
version and retrieval settings from config; source notices loaded once; `today` fixed for
the whole run, also after a resume), through the pacer in eval/pacing.py, and records the
provisional checks from eval/checks.py. Nothing is judged: behaviour pass, answer accuracy
and citation precision are left to the judge (Step 5d).

Run folder (dev: eval/reports/<run_id>/; test: under --out, outside the repository):
- run.json: fingerprint, recorded settings, status (running / complete / partial), one
  `segments` entry per start or resume (time, the run's `today` and fingerprint, commit
  as diagnostic metadata, usage, end status), and `redaction`: masks applied per file and
  rule (counts only; run.json does not count its own);
- results.jsonl: one line per record, appended and flushed to disk as each one finishes;
- summary.json, summary.md: rebuilt from results.jsonl (also by --summarize). They hold no
  timestamps, so rebuilding them reproduces the same bytes; run.json records the times.
  In full mode their operational section has two views: all attempts (every line, lines
  superseded on resume included, checked against run.json's segment usage) and the
  latest line per record (the answers the summary is about);
- spot_check.json (full mode): the SCORING §6 sample of answered records, judge and human
  fields empty. Entries are only ever added, so recorded verdicts are kept; --summarize
  does not touch it.

--retrieval-mode (dense | hybrid) and --rerank override the retrieval settings for one
invocation (app/retrieval/factory.py builds the retriever); they are part of the
fingerprint, so a resume needs the same flags. A reranking run's rows also record how many
candidates were reranked and which chunks' pairs were truncated.

--resume continues an interrupted run only if its fingerprint is unchanged: dataset,
record selection, source code, retrieval settings (and the reranker's model, revision and
length limit when reranking), metric cut-offs, index files and, in full mode, the LLM
settings, prompt file and source notices. It runs the records with no
result yet and, in full mode, those whose last result was a provider error.
--split test passes the shared gate (eval.dataset.authorize_split) before anything is
loaded or read, needs --out outside the repository, and adds one content-free line to
eval/reports/test_runs.log.

Full mode stops by itself and marks the run partial (exit code 3) when the daily request
budget or --max-requests would be exceeded, on a daily-limit 429 (tokens / requests per
day, or retry-after over 120 s: not retried; run.json records Groq's try-again time as
`provider_try_again_at`, which is not a resume time), when a per-minute 429 persists after
the provider's own retries, or after --stop-after-errors provider errors in a row. Ctrl-C
finishes the current record first (exit code 130); a second Ctrl-C stops at once.

Developer-only diagnostics: for model output the user never saw (every call of an
abstained or error record, earlier attempts of an answered one, and an answer's final
attempt when sentences were dropped) the per-call usage log keeps the model's parsed
output as `discarded_model_output`: sentences, factual flags, citations, abstain flag.
It is never shown to users, never used by a metric, never in spot_check.json and never
judge input; the judge scores only what the user saw.

Provider error text is never written or printed: run files, summaries and console
messages carry only its sanitized fields (eval.pacing.sanitize_provider_error), and
every text the runner writes or prints is masked for id- and key-like strings
(eval.redaction) on top of the configured-secret check.
"""

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from app.config import PROJECT_ROOT, Settings, get_settings
from eval.dataset import (
    EVAL_DIR,
    ConfirmationRefused,
    EvalQuestion,
    GoldIndexError,
    authorize_split,
    current_chunks,
    inside_repository,
    source_doc_ids,
    validate_file,
)
from eval.metrics import (
    MRR_K,
    RECALL_K,
    exclusion,
    record_metrics,
    summarize_answers,
    summarize_retrieval,
)
from eval.pacing import (
    Limits,
    PacedLLM,
    Pacer,
    StopRequested,
    describe_error,
    retry_allowed,
    sanitize_provider_error,
    try_again_in,
)
from eval.progress import quiet_progress_bars
from eval.redaction import RULE_NAMES, redact_counts

REPORTS_DIR = EVAL_DIR / "reports"
TEST_RUNS_LOG = REPORTS_DIR / "test_runs.log"
RUN_FILE, RESULTS_FILE = "run.json", "results.jsonl"
SUMMARY_JSON, SUMMARY_MD = "summary.json", "summary.md"
SPOT_CHECK = "spot_check.json"
SPOT_CHECK_PERCENT = 20  # SCORING §6
MODE_RETRIEVAL, MODE_FULL = "retrieval_only", "full"
RUN_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z_(dev|test)_([a-z_]+)(-[0-9]+)?")
EXIT_STOPPED = 3  # full mode stopped by a limit; --resume continues
# Explicit allow-lists, never a settings dump, so secrets cannot reach a run file.
FINGERPRINT_SETTINGS = (
    "retrieval_top_k",
    "retrieval_per_scheme_k",
    "retrieval_min_per_scheme",
    "retrieval_mode",
    "retrieval_rerank",
    "retrieval_candidates_k",
    "retrieval_rrf_k",
    "embedding_model",
    "embedding_revision",
    "embedding_device",
    "qdrant_collection",
)
RECORDED_SETTINGS = (*FINGERPRINT_SETTINGS, "embedding_batch_size")
RERANKER_FINGERPRINT_SETTINGS = ("reranker_model", "reranker_revision", "reranker_max_length")
RECORDED_RERANKER_SETTINGS = (*RERANKER_FINGERPRINT_SETTINGS, "reranker_batch_size")
LLM_FINGERPRINT_SETTINGS = (
    "llm_provider",
    "groq_model",
    "llm_temperature",
    "llm_reasoning_effort",
    "llm_max_completion_tokens",
    "llm_max_retries",
    "llm_prompt_version",
)
RECORDED_LLM_SETTINGS = (*LLM_FINGERPRINT_SETTINGS, "llm_timeout_s")
DEFAULT_TPM, DEFAULT_RPD, DEFAULT_STOP_AFTER_ERRORS = 8000, 1000, 3
# Source code that can change results; run folders under eval/reports are not code.
CODE_DIRS = ("app", "eval", "ingestion")
CODE_SUFFIXES = {".py", ".md"}

# (settings, indexed scheme_ids, exit stack) -> object with .retrieve(question, top_k=None)
RetrieverFactory = Callable[[Settings, list[str], ExitStack], object]
LLMFactory = Callable[[Settings], object]  # -> LLMProvider
LookupFactory = Callable[[object, Settings], Callable]  # (retriever, settings) -> ChunkLookup


class RunError(RuntimeError):
    """A run cannot be started, resumed or summarised as asked."""


# ---------------------------------------------------------------- small helpers


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes()) if path.exists() else "missing"


def _sha256_source(path: Path) -> str:
    """sha256 of a source file with CRLF line endings hashed as LF, so a line-ending
    rewrite (a checkout, stash or editor save) does not change the fingerprint. The file
    itself is never changed; any other byte change still changes the hash."""
    if not path.exists():
        return "missing"
    return _sha256_bytes(path.read_bytes().replace(b"\r\n", b"\n"))


def _guard_secrets(text: str, secrets: list[str], name: str) -> None:
    if any(secret and secret in text for secret in secrets):
        raise RunError(f"refusing to write a configured secret to {name}")


def replace_file(
    tmp: Path, path: Path, sleep: Callable[[float], None] = time.sleep, attempts: int = 5
) -> None:
    """os.replace, retried briefly: on Windows another process (an antivirus or indexer
    scan) can hold the target open for a moment, and the replace then fails."""
    for attempt in range(attempts):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            sleep(0.05 * 2**attempt)


CONSOLE = "console"


class MaskLog:
    """Masks applied per file and rule (counts only, never values). Files that are
    appended to (results.jsonl, the console, test_runs.log) accumulate across segments;
    files that are rewritten (summaries, spot check) keep the counts of their latest
    write. run.json cannot count itself and is left out."""

    def __init__(self) -> None:
        self.counts: dict[str, dict[str, int]] = {}

    def start(self, previous: dict | None = None) -> None:
        self.counts = {name: dict(c) for name, c in (previous or {}).items()}

    def add(self, name: str, counts: dict[str, int], *, appended: bool) -> None:
        base = self.counts.get(name) if appended else None
        self.counts[name] = {rule: (base or {}).get(rule, 0) + counts[rule] for rule in RULE_NAMES}

    def snapshot(self) -> dict[str, dict[str, int]]:
        return {name: dict(self.counts[name]) for name in sorted(self.counts) if name != RUN_FILE}


MASKS = MaskLog()


def say(message: object) -> None:
    """Console messages (stderr), masked like every run file."""
    text, counts = redact_counts(str(message))
    MASKS.add(CONSOLE, counts, appended=True)
    print(text, file=sys.stderr, flush=True)


def safe_text(text: str, secrets: list[str], name: str, *, appended: bool = False) -> str:
    """Text fit to write: a configured secret anywhere refuses the write (checked on the
    raw text, so masking can never hide part of one), then id- and key-like strings are
    masked and the masks counted."""
    _guard_secrets(text, secrets, name)
    masked, counts = redact_counts(text)
    MASKS.add(name, counts, appended=appended)
    return masked


def write_json(path: Path, data: dict, secrets: list[str]) -> None:
    """Atomic write (temp file + replace)."""
    text = safe_text(json.dumps(data, indent=2, ensure_ascii=False), secrets, path.name) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    replace_file(tmp, path)


def write_run(run_dir: Path, run: dict, secrets: list[str]) -> None:
    """run.json, with the current mask counts of the other run files."""
    run["redaction"] = MASKS.snapshot()
    write_json(run_dir / RUN_FILE, run, secrets)


def append_result(path: Path, row: dict, secrets: list[str]) -> None:
    """One line per record, flushed and synced so a crash loses at most the line in progress."""
    line = safe_text(json.dumps(row, ensure_ascii=False), secrets, path.name, appended=True)
    line += "\n"
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def load_results(path: Path) -> tuple[dict[str, dict], list[bytes], int]:
    """(latest row per id, complete raw lines, bytes in an incomplete last line).

    Only the last line may be incomplete (a crash while writing it); any other line that
    is not valid JSON means the file is damaged and the run cannot continue."""
    if not path.exists():
        return {}, [], 0
    parts = path.read_bytes().split(b"\n")
    tail = parts.pop()  # b"" when the file ends with a newline
    rows: dict[str, dict] = {}
    for n, raw in enumerate(parts, 1):
        try:
            row = json.loads(raw.decode("utf-8"))
        except ValueError:
            raise RunError(f"{path} line {n} is not valid JSON: the run file is damaged") from None
        rows[row["id"]] = row  # the latest line for an id wins
    return rows, parts, len(tail)


def parse_lines(lines: list[bytes]) -> list[dict]:
    """Every complete results line in file order, superseded lines included."""
    return [json.loads(raw.decode("utf-8")) for raw in lines]


def needs_run(row: dict | None) -> bool:
    """No result yet, or (full mode) the last result was a provider error."""
    return row is None or row.get("status") == "error"


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def _flatten(data: object, prefix: str = "") -> dict[str, object]:
    if isinstance(data, dict):
        out: dict[str, object] = {}
        for key, value in data.items():
            out |= _flatten(value, f"{prefix}.{key}" if prefix else str(key))
        return out
    return {prefix: data}


def fingerprint_diff(old: dict, new: dict) -> list[str]:
    """Dotted keys whose values differ (or exist on one side only)."""
    a, b = _flatten(old), _flatten(new)
    return sorted(k for k in a.keys() | b.keys() if a.get(k, "<absent>") != b.get(k, "<absent>"))


# ---------------------------------------------------------------- fingerprint


def code_fingerprint() -> str:
    """sha256 over the source files that can change results (tracked or not), with
    line endings normalized (see _sha256_source)."""
    digest = hashlib.sha256()
    for top in CODE_DIRS:
        for path in sorted((PROJECT_ROOT / top).rglob("*")):
            rel = path.relative_to(PROJECT_ROOT)
            if (
                path.is_file()
                and path.suffix in CODE_SUFFIXES
                and "__pycache__" not in rel.parts
                and not rel.is_relative_to(REPORTS_DIR.relative_to(PROJECT_ROOT))
            ):
                digest.update(f"{rel.as_posix()}\n{_sha256_source(path)}\n".encode())
    return digest.hexdigest()


def current_documents(settings: Settings) -> dict[str, dict]:
    """doc_id -> current version, scheme, content hash and chunk-file hash (manifest)."""
    from ingestion.embed_index import chunks_path
    from ingestion.manifest import current_row, load_manifest

    rows = load_manifest(settings.manifest_csv)
    docs: dict[str, dict] = {}
    for doc_id in sorted({r.doc_id for r in rows}):
        row = current_row(rows, doc_id)
        chunks = chunks_path(settings.processed_dir / doc_id / f"v{row.version}")
        docs[doc_id] = {
            "scheme_id": row.scheme_id,
            "version": row.version,
            "content_hash": row.content_hash,
            "chunks_sha256": _sha256_file(chunks),
        }
    return docs


def llm_fingerprint(settings: Settings) -> dict:
    """LLM settings (allow-listed), the prompt file and the source notices shown."""
    from app.rag.answer import PROMPT_DIR, load_notices

    notices = json.dumps(load_notices(settings.sources_csv), sort_keys=True, ensure_ascii=False)
    return {
        **{key: getattr(settings, key) for key in LLM_FINGERPRINT_SETTINGS},
        "prompt_sha256": _sha256_source(PROMPT_DIR / f"{settings.llm_prompt_version}.md"),
        "notices_sha256": _sha256_bytes(notices.encode()),
    }


def fingerprint(
    settings: Settings, *, mode: str, split: str, dataset_sha256: str, selection: list[str]
) -> dict:
    from ingestion.chunk import CHUNKER_VERSION

    fp = {
        "mode": mode,
        "split": split,
        "dataset_sha256": dataset_sha256,
        "selection": selection,
        "metrics": {"recall_k": RECALL_K, "mrr_k": MRR_K},
        "settings": {key: getattr(settings, key) for key in FINGERPRINT_SETTINGS},
        "index": {
            "chunker_version": CHUNKER_VERSION,
            "index_meta_sha256": _sha256_file(settings.index_meta_path),
            "documents": current_documents(settings),
        },
    }
    if settings.retrieval_rerank:
        fp["reranker"] = {key: getattr(settings, key) for key in RERANKER_FINGERPRINT_SETTINGS}
    if mode == MODE_FULL:
        fp["llm"] = llm_fingerprint(settings)
    fp["code_sha256"] = code_fingerprint()
    return fp


# ---------------------------------------------------------------- model, index and LLM


class CachedEmbedder:
    """Embeds each question once: the pipeline and metrics retrievals share the vector."""

    def __init__(self, inner: object) -> None:
        self.inner = inner
        self._last: tuple[str, object] | None = None

    def embed_query(self, text: str) -> object:
        if self._last is None or self._last[0] != text:
            self._last = (text, self.inner.embed_query(text))
        return self._last[1]


def make_retriever(settings: Settings, indexed: list[str], stack: ExitStack) -> object:
    """The pipeline's own retriever (app.retrieval.factory) over BGE-M3, the local Qdrant
    store and, when the settings ask for it, the reranker."""
    from app.embeddings.bge_m3 import BGEM3Embedder
    from app.retrieval.factory import build_retriever
    from app.vectorstore import open_client

    print("Loading embedding model…", file=sys.stderr)
    reranker = None
    with quiet_progress_bars():
        embedder = CachedEmbedder(BGEM3Embedder(settings))
        embedder.inner.embed_query("warm-up")  # the first call is slow; keep it out of timings
        if settings.retrieval_rerank:
            from app.retrieval.rerank import BGEReranker, Reranker

            print("Loading reranker…", file=sys.stderr)
            scorer = BGEReranker(settings)
            scorer.score("warm-up", ["warm-up"])  # likewise
            reranker = Reranker(scorer, settings.reranker_max_length)
    client = stack.enter_context(open_client(settings))
    return build_retriever(client, embedder, settings, indexed, reranker=reranker)


def make_llm(settings: Settings) -> object:
    """The configured provider, as scripts/ask.py creates it, plus the eval's retry hook:
    a daily-limit 429 is not retried (eval.pacing.retry_allowed)."""
    from app.llm.provider import GroqProvider

    return GroqProvider(settings, should_retry=retry_allowed)


def make_lookup(retriever: object, settings: Settings) -> Callable:
    """Cited-chunk lookup on the retriever's own Qdrant client."""
    from app.rag.citations import qdrant_lookup

    return qdrant_lookup(retriever.client, settings.qdrant_collection)


def setup_logging(settings: Settings) -> None:
    """The app's logging, as scripts/ask.py sets it up: stderr, configured secrets masked.
    The provider logs only allow-listed rate-limit headers, never error bodies."""
    from app.logging_config import configure_logging

    configure_logging(settings)


@dataclass(frozen=True)
class Backends:
    """Factories for the model, index, LLM, logging and clock; tests replace them."""

    retriever: RetrieverFactory = make_retriever
    llm: LLMFactory = make_llm
    lookup: LookupFactory = make_lookup
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    logging: Callable[[Settings], None] = setup_logging
    today: Callable[[], date] = date.today  # read once, when a full run starts


@dataclass
class FullMode:
    """What a full-mode invocation needs beyond retrieval."""

    llm: object  # LLMProvider, created before anything is written
    limits: Limits
    stop_after_errors: int
    backends: Backends


def current_manifest(settings: Settings) -> dict:
    from ingestion.manifest import current_row, load_manifest

    rows = load_manifest(settings.manifest_csv)
    return {doc_id: current_row(rows, doc_id) for doc_id in sorted({r.doc_id for r in rows})}


# ---------------------------------------------------------------- result rows


def retrieval_row(record: EvalQuestion, pipeline: object, ranked: object) -> dict:
    """One results.jsonl line: the record's labels, both retrieval lists and the metrics."""
    ranked_items = [
        {"chunk_id": c.chunk_id, "scheme_id": c.scheme_id, "score": round(c.score, 6)}
        for c in ranked.chunks[:MRR_K]
    ]
    context = [c.chunk_id for c in pipeline.chunks]
    gold = record.gold_chunk_ids
    row = {
        "id": record.id,
        "question": record.question,
        "record_status": record.status,
        "expected_behaviour": record.expected_behaviour,
        "language": record.language,
        "script": record.script,
        "categories": record.categories,
        "expected_schemes": record.expected_schemes,
        "gold_mode": record.gold_mode,
        "gold_chunk_ids": gold,
        "excluded": exclusion(record.expected_behaviour, record.status, gold),
        "scope": {
            "mode": pipeline.scope.mode,
            "queried": list(pipeline.queried),
            "not_indexed": list(pipeline.scope.not_indexed),
        },
        "ranked": ranked_items,
        "context": context,
        "metrics": (
            record_metrics([i["chunk_id"] for i in ranked_items], context, gold, record.gold_mode)
            if gold
            else None
        ),
        "timings_ms": {"retrieval": pipeline.duration_ms},
    }
    rerank = getattr(pipeline, "rerank", None)  # only when a reranker ran
    if rerank is not None:
        row["rerank"] = {"candidates": rerank.candidates, "truncated": list(rerank.truncated)}
    row["completed_at"] = _now()
    return row


def full_row(
    record: EvalQuestion, result: object, ranked: object, usage: dict, wall_ms: float
) -> dict:
    """A retrieval row plus the pipeline result, the provisional checks and pacing.

    The result's retrieval block is not repeated: scope and final passage ids are in the
    row, and passage text is in the chunk files under the same ids."""
    from eval.checks import provisional

    row = retrieval_row(record, result.retrieval, ranked)
    completed_at = row.pop("completed_at")
    t = result.timings_ms
    # Sanitized by PacedLLM: no provider error text reaches the result.
    errors = [c["error"] for c in usage["calls"] if c["error"]]
    row |= {
        "status": result.status,
        "error": errors[-1] if result.status == "error" and errors else None,
        "answer": result.model_dump(mode="json", exclude={"question", "retrieval"}),
        "provisional": provisional(record, result),
        "pacing": usage,
        "timings_ms": {
            "retrieval": t.get("retrieval", 0.0),
            "llm": t.get("llm", 0.0),
            "total": t.get("total", 0.0),
            "wall": round(wall_ms, 1),  # includes pacing waits and 429 back-off
        },
        "completed_at": completed_at,
    }
    return row


def discarded_outputs(result: object, outputs: list[dict | None]) -> dict[int, dict]:
    """Model output the user never saw, wholly or partly (developer-only diagnostics):
    every call of an abstained or error record; for an answered record, the earlier
    attempts, and the final one too when sentences were dropped from it."""
    last = len(outputs) - 1
    if result.status == "answered":
        keep = [*range(last), *([last] if result.dropped else [])]
    else:
        keep = list(range(len(outputs)))
    return {i: outputs[i] for i in keep if outputs[i] is not None}


# ---------------------------------------------------------------- summary


def build_summary(run: dict, rows: dict[str, dict], lines: list[dict] | None = None) -> dict:
    """`rows`: the latest line per record; `lines`: every results line, superseded ones
    included (full mode's all-attempts usage view; default: `rows`)."""
    selection = run["fingerprint"]["selection"]
    present = [rows[i] for i in selection if i in rows]
    missing = [i for i in selection if i not in rows]
    full = run["mode"] == MODE_FULL
    if full:
        errors = [r["id"] for r in present if r["status"] == "error"]
        records = {
            "selected": len(selection),
            "completed": len(present) - len(errors),
            "errors": errors,
            "missing": missing,
        }
    else:
        records = {"selected": len(selection), "completed": len(present), "missing": missing}
    summary = {
        "run_id": run["run_id"],
        "mode": run["mode"],
        "split": run["split"],
        "status": run["status"],
        "status_reason": run.get("status_reason"),
        "dataset_sha256": run["fingerprint"]["dataset_sha256"],
        "records": records,
        "retrieval": summarize_retrieval(present),
    }
    if full:
        max_tokens = run.get("settings", {}).get("llm_max_completion_tokens")
        summary["answers"] = summarize_answers(
            present,
            max_tokens,
            lines=present if lines is None else lines,
            segments=run.get("segments"),
        )
    return summary


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _whole(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0f}"


def _ids(ids: list[str]) -> str:
    return ", ".join(ids) if ids else "none"


def _block_row(name: str, block: dict) -> str:
    complete = block["evidence_complete"]
    return (
        f"| {name} | {block['n']} | {_pct(block['recall_at_5'])} | {_num(block['mrr_at_10'])} "
        f"| {_pct(block['gold_in_context'])} | {_pct(complete['value'])} (n={complete['n']}) |"
    )


def _answer_row(name: str, block: dict) -> str:
    return (
        f"| {name} | {block['n']} | {block['answered']} | {block['abstained']} "
        f"| {block['error']} | {sum(block['blocking'].values())} "
        f"| {block['must_not_contain_literal']} | {block['notices_shown']} |"
    )


def render_all_attempts(all_op: dict) -> list[str]:
    t, seg = all_op["totals"], all_op["segments"]
    superseded = _ids([f"line {s['line']} {s['id']} ({s['status']})" for s in all_op["superseded"]])
    if not seg["compared"]:
        check = f"not compared ({seg['reason']})"
    elif seg["all_match"]:
        check = "matches on every field"
    else:
        check = "differs: " + "; ".join(
            f"{field} {t[field]} in lines vs {seg['sums'][field]} in segments"
            for field, ok in seg["matches"].items()
            if not ok
        )
    return [
        "",
        "### All attempts (every results line, including lines superseded on resume)",
        "",
        f"- Results lines: {all_op['lines']} · superseded on resume: {superseded}.",
        f"- Requests: {t['requests']} · provider calls (failed calls included): {t['calls']} "
        f"· HTTP 429: {t['http_429']} · transport retries: {t['transport_retries']}.",
        f"- Tokens: prompt {t['prompt_tokens']}, completion {t['completion_tokens']} (a failed "
        f"call counts 0) · pacing waits: {t['pacing_wait_s']} s.",
        f"- Against run.json segment usage ({seg['segments']} segment(s)): {check}.",
    ]


def render_operational(op: dict, all_op: dict | None = None) -> list[str]:
    lat, fl, est, tok = op["latency_ms"], op["finish_length"], op["prompt_estimate"], op["tokens"]
    drops = ", ".join(f"{rule}: {n}" for rule, n in op["dropped"]["by_rule"].items())
    tokens = "; ".join(
        f"{kind} total {t['total']}, mean {_whole(t['mean'])}, p95 {_whole(t['p95'])}"
        for kind, t in tok.items()
    )
    head = ["", "## Operational"]
    if all_op is not None:
        head += render_all_attempts(all_op)
        head += ["", "### Latest line per record (the answers above)"]
    return head + [
        "",
        f"- Latency (retrieval + LLM; excludes pacing waits and 429 back-off), n = {lat['n']}: "
        f"p50 {_whole(lat['p50'])} ms, p95 {_whole(lat['p95'])} ms.",
        f"- Wall-clock over records: {op['wall_s']} s, including pacing waits of "
        f"{op['pacing_wait_s']} s. Requests: {op['requests']} (LLM calls: {op['llm_calls']}).",
        f"- Answer retries: {op['answer_retries']} · transport retries: "
        f"{op['transport_retries']} · HTTP 429: {op['http_429']} · unparseable attempts: "
        f"{op['unparseable_attempts']}.",
        f"- Dropped sentences: {op['dropped']['sentences']}"
        + (f" ({drops})" if drops else "")
        + f" · W1 warnings: {op['w1_warnings']['total']} in {op['w1_warnings']['records']} "
        f"record(s) · labels added: {op['labels']['added']}, rejected: {op['labels']['rejected']}.",
        f"- finish_reason=length: {fl['length']}/{fl['calls']} calls ({_pct(fl['per_call'])}), "
        f"{fl['records_with_length']}/{fl['records']} records ({_pct(fl['per_record'])}).",
        f"- Tokens per record: {tokens}.",
        f"- Prompt estimate (characters / 3) vs actual, mean over {est['calls']} call(s): "
        f"{_whole(est['mean_estimated'])} vs {_whole(est['mean_actual'])}.",
        _near_cap_line(op.get("near_cap")),
    ]


def _near_cap_line(near: dict | None) -> str:
    if not near or near["threshold_tokens"] is None:
        return "- Near the completion cap: n/a (output limit not recorded)."
    return (
        f"- Near the completion cap (an attempt used >= {near['threshold_tokens']} completion "
        f"tokens, 80% of the limit): {near['records']} record(s)"
        + (f" ({', '.join(near['ids'])})" if near["ids"] else "")
        + "."
    )


def _confusion_lines(view: dict) -> list[str]:
    precision = "n/a" if view["precision"] is None else f"{view['tp']}/{view['tp'] + view['fp']}"
    recall = "n/a" if view["recall"] is None else f"{view['tp']}/{view['tp'] + view['fn']}"
    return [
        f"- Precision: {precision} ({_pct(view['precision'])}) · Recall: {recall} "
        f"({_pct(view['recall'])})",
        f"- Answered on an abstain record: {_ids(view['answered_on_abstain'])}",
        f"- Abstained on an answerable record: {_ids(view['abstained_on_answerable'])}",
    ]


def render_answers(a: dict) -> list[str]:
    head = (
        "| Group | n | Answered | Abstained | Error | Blocking findings "
        "| must_not_contain literal flags | Notices shown |\n"
        "|---|---|---|---|---|---|---|---|"
    )
    out = [
        "",
        "## Answers: provisional (code-only), ready records",
        "",
        a["label"][:1].upper() + a["label"][1:],  # the same label as summary.json
        "",
        head,
        _answer_row("all", a["overall"]),
    ]
    for title, key in (
        ("behaviour", "by_behaviour"),
        ("scheme (a multi-scheme record counts under each)", "by_scheme"),
        ("language", "by_language"),
    ):
        out += ["", f"### By {title}", "", head]
        out += [_answer_row(name, block) for name, block in a[key].items()]
    if a["drafts"]["n"]:
        out += ["", "Drafts (not headline):", "", head, _answer_row("drafts", a["drafts"])]
    sources = a["overall"]["abstained_by_source"]
    out += ["", "Abstained by source: " + (_ids([f"{k} {v}" for k, v in sources.items()])) + "."]

    ab = a["abstention"]
    model = ab["model_chosen_only"]
    forced = [
        f"{source} ({', '.join(ids)})" for source, ids in ab["forced_abstentions"].items() if ids
    ]
    out += [
        "",
        "### Abstention (provisional)",
        "",
        "Positive class: abstain records. Population: ready, non-error records excluding "
        f"follow_up (n = {ab['population']}; decided by code: {ab['decided']}).",
        "",
        "All pipeline abstentions:",
        "",
        *_confusion_lines(ab),
        f"- Pending judge (answered, no factual sentence): {_ids(ab['pending_judge'])}",
        "",
        "Sensitivity view, abstentions the model chose (abstain=true) only; records the "
        f"pipeline forced to abstain are left out (n = {model['population']}; decided: "
        f"{model['decided']}):",
        "",
        *_confusion_lines(model),
        "- Forced abstentions by source: " + ("; ".join(forced) if forced else "none"),
    ]
    fu = a["follow_up"]
    out += [
        "",
        "### follow_up (expected to fail until Week 4)",
        "",
        f"- n = {fu['n']} · abstained: {_ids(fu['abstained'])} · answered: "
        f"{_ids(fu['answered'])} · error: {_ids(fu['error'])} · abstention rate: "
        f"{_pct(fu['abstention_rate'])}",
        "",
        "### Blocking findings (decided by code)",
        "",
    ]
    out += [f"- {code}: {', '.join(ids)}" for code, ids in a["blocking"].items()] or ["- none"]
    out += ["", "### must_not_contain literal matches (flags for review, not verdicts)", ""]
    out += [f"- {m['id']}: {'; '.join(m['items'])}" for m in a["must_not_contain_literal"]] or [
        "- none"
    ]
    pj = a["pending_judge"]
    criteria = _ids([f"{k} {v}" for k, v in pj["criteria"].items()])
    out += [
        "",
        "### Pending judge (5d)",
        "",
        f"- Records with criteria left for the judge: {pj['records']}. Criteria: {criteria}.",
    ]
    if a["errors"]:
        out.append(f"- Provider errors (--resume re-runs them): {', '.join(a['errors'])}")
    return out + render_operational(a["operational"], a.get("operational_all_attempts"))


def render_summary(summary: dict) -> str:
    r = summary["retrieval"]
    records = summary["records"]
    head = (
        "| Group | n | Recall@5 | MRR@10 | Gold in context | Evidence completeness (gold_mode all) |\n"
        "|---|---|---|---|---|---|"
    )
    detail = (
        "no LLM calls"
        if summary["mode"] == MODE_RETRIEVAL
        else "answers generated; provisional code-only checks, no judge"
    )
    out = [
        f"# Eval run {summary['run_id']}",
        "",
        f"Mode: {summary['mode']} ({detail}) · split: {summary['split']} · "
        f"status: {summary['status']}"
        + (f" ({summary['status_reason']})" if summary.get("status_reason") else "")
        + f" · records: {records['completed']}/{records['selected']}"
        + (f" · provider errors: {len(records['errors'])}" if "errors" in records else ""),
        f"Dataset SHA-256: {summary['dataset_sha256']}",
        "",
        f"## Retrieval: ready records with gold labels (n = {r['headline']['n']})",
        "",
        head,
        _block_row("all", r["headline"]),
    ]
    for title, key in (
        ("gold_mode", "by_gold_mode"),
        ("scheme (a multi-scheme record counts under each)", "by_scheme"),
        ("language", "by_language"),
        ("behaviour", "by_behaviour"),
    ):
        out += ["", f"### By {title}", "", head]
        out += [_block_row(name, block) for name, block in r[key].items()]
    out += ["", "## Excluded from the headline", ""]
    out += [
        f"- {reason.replace('_', ' ')}: {len(ids)}" + (f" ({', '.join(ids)})" if ids else "")
        for reason, ids in r["excluded"].items()
    ]
    if r["drafts"]["n"]:
        out += ["", "Drafts (computed, not headline):", "", head, _block_row("drafts", r["drafts"])]
    lengths = " · ".join(f"{k}: {v}" for k, v in r["list_lengths"].items()) or "n/a"
    contexts = " · ".join(f"{k}: {v}" for k, v in r["context_lengths"].items()) or "n/a"
    out += [
        "",
        "## Retrieval list lengths (headline records)",
        "",
        f"- Ranked list (top {MRR_K}): {lengths}. {r['short_lists']} shorter than {MRR_K}: "
        "missing ranks count as misses.",
        f"- Final set given to the LLM: {contexts}.",
    ]
    if "answers" in summary:
        out += render_answers(summary["answers"])
    if records["missing"]:
        out += ["", f"Not run yet: {', '.join(records['missing'])}"]
    return "\n".join(out) + "\n"


def write_summary(
    run_dir: Path,
    run: dict,
    rows: dict[str, dict],
    secrets: list[str],
    lines: list[dict] | None = None,
) -> str:
    summary = build_summary(run, rows, lines)
    write_json(run_dir / SUMMARY_JSON, summary, secrets)
    text = safe_text(render_summary(summary), secrets, SUMMARY_MD)
    (run_dir / SUMMARY_MD).write_text(text, encoding="utf-8", newline="\n")
    return text


# ---------------------------------------------------------------- spot-check sample


def in_spot_check(run_id: str, record_id: str) -> bool:
    digest = hashlib.sha256(f"{run_id}:{record_id}".encode()).hexdigest()
    return int(digest, 16) % 100 < SPOT_CHECK_PERCENT


def _spot_entry(row: dict) -> dict:
    a = row["answer"]
    return {
        "id": row["id"],
        "reason": "sample",
        "record_status": row["record_status"],
        "expected_behaviour": row["expected_behaviour"],
        "question": row["question"],
        "notices": [n["text"] for n in a["notices"]],
        "sentences": [
            {k: s[k] for k in ("text", "is_factual", "citation_numbers", "scheme_id")}
            for s in a["sentences"]
        ],
        "citations": [
            {
                k: c[k]
                for k in (
                    "number",
                    "chunk_id",
                    "doc_id",
                    "document_title",
                    "section",
                    "page_start",
                    "page_end",
                )
            }
            for c in a["citations"]
        ],
        "judge": None,
        "human": {"verdict": None, "note": None},
    }


def update_spot_check(run_dir: Path, run: dict, rows: dict[str, dict], secrets: list[str]) -> None:
    """Add newly sampled answered records; existing entries (and any verdicts) are kept."""
    path = run_dir / SPOT_CHECK
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = {
            "run_id": run["run_id"],
            "rule": f'answered records where sha256(run_id + ":" + id) mod 100 < '
            f"{SPOT_CHECK_PERCENT} (SCORING §6)",
            "entries": [],
        }
    selection = run["fingerprint"]["selection"]
    have = {e["id"] for e in data["entries"]}
    for record_id in selection:
        row = rows.get(record_id)
        if (
            row is not None
            and row.get("status") == "answered"
            and record_id not in have
            and in_spot_check(run["run_id"], record_id)
        ):
            data["entries"].append(_spot_entry(row))
    order = {record_id: n for n, record_id in enumerate(selection)}
    data["entries"].sort(key=lambda e: order.get(e["id"], len(order)))
    write_json(path, data, secrets)


# ---------------------------------------------------------------- run


class Interrupt:
    """First Ctrl-C: finish the current record, then stop. A second one stops at once."""

    def __init__(self) -> None:
        self._requested = False

    def requested(self) -> bool:
        return self._requested

    def handle(self, _signum: int, _frame: object) -> None:
        if self._requested:
            raise KeyboardInterrupt
        self._requested = True
        print(
            "\nCtrl-C: stopping after the current record (press again to stop now)",
            file=sys.stderr,
            flush=True,
        )


@contextmanager
def graceful_interrupt() -> Iterator[Interrupt]:
    interrupt = Interrupt()
    try:
        previous = signal.signal(signal.SIGINT, interrupt.handle)
        installed = True
    except ValueError:  # not the main thread: keep the default behaviour
        installed = False
    try:
        yield interrupt
    finally:
        if installed:
            signal.signal(signal.SIGINT, previous)


def log_test_run(event: str, run: dict) -> None:
    """One content-free line per test-split access: no paths, questions or results."""
    TEST_RUNS_LOG.parent.mkdir(parents=True, exist_ok=True)
    prompt = f" prompt={run['settings']['llm_prompt_version']}" if run["mode"] == MODE_FULL else ""
    line = (
        f"{_now()} event={event} run_id={run['run_id']} mode={run['mode']} "
        f"commit={run['commit']} records={len(run['fingerprint']['selection'])}{prompt}"
    )
    masked, counts = redact_counts(line)
    MASKS.add(TEST_RUNS_LOG.name, counts, appended=True)
    with TEST_RUNS_LOG.open("a", encoding="utf-8", newline="\n") as f:
        f.write(masked + "\n")


def new_run_dir(out_root: Path, split: str, mode: str) -> tuple[str, Path]:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    base = f"{stamp}_{split}_{'retrieval' if mode == MODE_RETRIEVAL else mode}"
    run_id, n = base, 1
    while (out_root / run_id).exists():
        n += 1
        run_id = f"{base}-{n}"
    (out_root / run_id).mkdir(parents=True)
    return run_id, out_root / run_id


def indexed_schemes(settings: Settings) -> list[str]:
    return sorted({doc["scheme_id"] for doc in current_documents(settings).values()})


def select(records: list[EvalQuestion], ids: str | None, limit: int | None) -> list[str]:
    order = [r.id for r in records]
    if ids:
        wanted = [i.strip() for i in ids.split(",") if i.strip()]
        unknown = [i for i in wanted if i not in order]
        if unknown:
            raise RunError(f"unknown record id(s): {', '.join(unknown)}")
        order = [i for i in order if i in set(wanted)]
    return order[:limit] if limit else order


def load_run(run_dir: Path, split: str) -> dict:
    path = run_dir / RUN_FILE
    if not path.is_file():
        raise RunError(f"no run at {run_dir}")
    run = json.loads(path.read_text(encoding="utf-8"))
    if run.get("split") != split:
        raise RunError(f"run {run.get('run_id')} is a {run.get('split')} run, not {split}")
    return run


def run_retrieval(
    todo: list[EvalQuestion], retriever: object, results: Path, secrets: list[str]
) -> None:
    for n, record in enumerate(todo, 1):
        with quiet_progress_bars():
            pipeline = retriever.retrieve(record.question)
            ranked = retriever.retrieve(record.question, top_k=MRR_K)
        append_result(results, retrieval_row(record, pipeline, ranked), secrets)
        say(f"[{n}/{len(todo)}] {record.id}")


DAILY_STOP_MESSAGE = (
    "Stopped: daily limit. Resume once the daily token budget has reset (check the Groq "
    "console); resuming at the provider's try-again time will run about one record."
)


def _utc_in(seconds: float | None) -> str | None:
    if seconds is None:
        return None
    return (datetime.now(UTC) + timedelta(seconds=seconds)).isoformat(timespec="seconds")


def run_full(
    todo: list[EvalQuestion],
    run: dict,
    settings: Settings,
    retriever: object,
    full: FullMode,
    results: Path,
    secrets: list[str],
    meter: dict,
) -> tuple[int, str | None, list[str]]:
    """(exit code, stop reason, console lines for the stop). Stops before a record when a
    limit is reached. `meter` receives the PacedLLM and Pacer, for the segment's usage."""
    from app.rag.answer import answer_question, load_notices

    b = full.backends
    with graceful_interrupt() as interrupt:
        pacer = Pacer(full.limits, clock=b.clock, sleep=b.sleep, should_stop=interrupt.requested)
        llm = PacedLLM(full.llm, pacer, max_retries=settings.llm_max_retries, capture_outputs=True)
        meter |= {"llm": llm, "pacer": pacer}
        lookup = b.lookup(retriever, settings)
        manifest = current_manifest(settings)
        notices = load_notices(settings.sources_csv)  # loaded once per invocation
        today = date.fromisoformat(run["today"])  # fixed when the run was created
        errors_in_row = 0
        for n, record in enumerate(todo, 1):
            if interrupt.requested():
                return 130, "interrupted", ["Stopped: interrupted"]
            stop = pacer.budget_stop()
            if stop:
                lines = [f"Stopped: request budget: {stop}"]
                reset = _utc_in(pacer.requests_reset_in())
                if reset:
                    lines.append(f"The daily request limit resets at about {reset}")
                return EXIT_STOPPED, f"request budget: {stop}", lines
            llm.start_record()
            started = b.clock()
            try:
                with quiet_progress_bars():
                    result = answer_question(
                        record.question,
                        retriever=retriever,
                        llm=llm,
                        lookup=lookup,
                        manifest=manifest,
                        today=today,
                        prompt_version=settings.llm_prompt_version,
                        notices=notices,
                    )
                    ranked = retriever.retrieve(record.question, top_k=MRR_K)
            except StopRequested:
                return 130, "interrupted", ["Stopped: interrupted"]
            usage = llm.usage()
            # Developer-only diagnostics: model output the user never saw.
            for i, output in discarded_outputs(result, llm.outputs()).items():
                usage["calls"][i]["discarded_model_output"] = output
            row = full_row(record, result, ranked, usage, (b.clock() - started) * 1000)
            append_result(results, row, secrets)
            waited = f", waited {usage['wait_s']:.1f} s" if usage["wait_s"] else ""
            failed = f": {describe_error(row['error'])}" if row["error"] else ""
            say(
                f"[{n}/{len(todo)}] {record.id} {result.status}{failed} "
                f"({usage['requests']} request(s){waited})"
            )
            if llm.daily_limited:
                info = llm.daily_limited
                run["provider_try_again_at"] = _utc_in(try_again_in(info))
                return (
                    EXIT_STOPPED,
                    f"daily limit: {describe_error(info)}",
                    [
                        DAILY_STOP_MESSAGE,
                        f"Detail: {describe_error(info)}",
                        "Provider try-again time (Groq's, UTC; not a resume time): "
                        + (run["provider_try_again_at"] or "not stated"),
                    ],
                )
            if llm.rate_limited:
                reason = f"persistent {describe_error(llm.rate_limited)}"
                return EXIT_STOPPED, reason, [f"Stopped: {reason}"]
            errors_in_row = errors_in_row + 1 if result.status == "error" else 0
            if errors_in_row >= full.stop_after_errors:
                reason = f"{errors_in_row} provider errors in a row"
                return EXIT_STOPPED, reason, [f"Stopped: {reason}"]
    return 0, None, []


def execute(
    run_dir: Path,
    run: dict,
    records: dict[str, EvalQuestion],
    settings: Settings,
    factory: RetrieverFactory,
    full: FullMode | None = None,
) -> int:
    """Run every selected record that still needs a result; always leaves run.json and the
    summary consistent with results.jsonl, also on errors, limits and Ctrl-C."""
    secrets = settings.secret_values()
    results = run_dir / RESULTS_FILE
    selection = run["fingerprint"]["selection"]
    rows, lines_before, _ = load_results(results)
    todo = [records[i] for i in selection if needs_run(rows.get(i))]
    run.update(status="running", status_reason=None, updated_at=_now())
    if run["mode"] == MODE_FULL:
        run["provider_try_again_at"] = None  # set again only by a new daily-limit stop
    segment = start_segment(run)
    write_run(run_dir, run, secrets)
    exit_code, reason, stop_lines, meter = 0, None, [], {}
    try:
        if todo:
            with ExitStack() as stack:
                retriever = factory(settings, indexed_schemes(settings), stack)
                if full is None:
                    run_retrieval(todo, retriever, results, secrets)
                else:
                    exit_code, reason, stop_lines = run_full(
                        todo, run, settings, retriever, full, results, secrets, meter
                    )
    except KeyboardInterrupt:
        exit_code, reason = 130, "interrupted"
    except Exception as exc:
        exit_code, reason = 1, f"error: {type(exc).__name__}"
        raise
    finally:
        rows, lines_after, _ = load_results(results)
        done = sum(1 for i in selection if not needs_run(rows.get(i)))
        if reason is None and done < len(selection):  # full mode: records ended in an error
            exit_code, reason = EXIT_STOPPED, "provider errors: --resume re-runs those records"
        complete = done == len(selection) and reason is None
        counts = {"selected": len(selection), "completed": done}
        if run["mode"] == MODE_FULL:
            counts["errors"] = sum(
                1 for i in selection if (rows.get(i) or {}).get("status") == "error"
            )
        run.update(
            status="complete" if complete else "partial",
            status_reason=None if complete else reason,
            updated_at=_now(),
            counts=counts,
        )
        end_segment(segment, run, len(lines_after) - len(lines_before), meter)
        write_run(run_dir, run, secrets)  # the status first, in case a later write fails
        text = write_summary(run_dir, run, rows, secrets, parse_lines(lines_after))
        if run["mode"] == MODE_FULL:
            update_spot_check(run_dir, run, rows, secrets)
        write_run(run_dir, run, secrets)  # again, with the summaries' mask counts
    print(text)  # already masked by write_summary
    if not complete:
        for line in stop_lines or [f"Stopped: {reason}"]:
            say(line)
        extra = " --split test --file <test file> --out <folder>" if run["split"] == "test" else ""
        say(f"Resume with: uv run python -m eval.run_eval --resume {run['run_id']}{extra}")
    say(f"Run folder: {run_dir}")
    return exit_code


def start_segment(run: dict) -> dict:
    """Audit entry for this start or resume. It keeps the run's original `today` and
    fingerprint; the commit is diagnostic metadata only (code changes that matter are
    caught by the fingerprint's code hash)."""
    segments = run.setdefault("segments", [])
    segment = {
        "number": len(segments) + 1,
        "started_at": _now(),
        "ended_at": None,
        "today": run.get("today"),
        "fingerprint_sha256": run["fingerprint_sha256"],
        "commit": _git_commit(),
        "status": "running",
        "status_reason": None,
        "lines_written": 0,
        "usage": None,
    }
    segments.append(segment)
    return segment


def end_segment(segment: dict, run: dict, lines_written: int, meter: dict) -> None:
    segment.update(
        ended_at=_now(),
        status=run["status"],
        status_reason=run["status_reason"],
        lines_written=lines_written,
    )
    if "llm" in meter:  # full mode: what this segment used, superseded lines included
        segment["usage"] = {
            **meter["llm"].totals,
            "pacing_wait_s": round(meter["pacer"].wait_s, 2),
        }


def main(
    argv: list[str] | None = None,
    *,
    retriever_factory: RetrieverFactory | None = None,
    backends: Backends | None = None,
) -> int:
    for stream in (sys.stdout, sys.stderr):  # redirected output on Windows defaults to cp1252
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument(
        "--file", type=Path, help="dataset (default eval/dev.jsonl; required for test)"
    )
    parser.add_argument(
        "--out", type=Path, help="parent folder for runs (default eval/reports; required for test)"
    )
    parser.add_argument(
        "--retrieval-only", action="store_true", help="retrieval metrics only, no LLM"
    )
    parser.add_argument("--ids", help="comma-separated record ids (new runs only)")
    parser.add_argument("--limit", type=int, help="first N selected records (new runs only)")
    parser.add_argument(
        "--retrieval-mode", choices=("dense", "hybrid"), help="override RETRIEVAL_MODE"
    )
    parser.add_argument(
        "--rerank", action="store_true", help="rerank with the cross-encoder (RETRIEVAL_RERANK)"
    )
    pacing = parser.add_argument_group("full mode pacing (each invocation)")
    pacing.add_argument("--tpm", type=int, help=f"tokens per minute (default {DEFAULT_TPM})")
    pacing.add_argument("--rpd", type=int, help=f"requests per day (default {DEFAULT_RPD})")
    pacing.add_argument("--max-requests", type=int, help="stop before exceeding N requests")
    pacing.add_argument(
        "--stop-after-errors",
        type=int,
        help=f"stop after N provider errors in a row (default {DEFAULT_STOP_AFTER_ERRORS})",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--resume", metavar="RUN_ID")
    action.add_argument("--summarize", metavar="RUN_ID")
    args = parser.parse_args(argv)

    # 1. Arguments and paths only: nothing is opened yet.
    existing = args.resume or args.summarize
    if existing and (args.ids or args.limit is not None):
        parser.error("--ids and --limit apply to new runs only")
    if existing and args.retrieval_only:
        parser.error("--retrieval-only applies to new runs only (a run keeps its mode)")
    if args.summarize and (args.retrieval_mode or args.rerank):
        parser.error("--retrieval-mode and --rerank do not apply to --summarize")
    if existing and not RUN_ID.fullmatch(existing):
        parser.error(f"not a run id: {existing!r}")
    if existing and RUN_ID.fullmatch(existing).group(1) != args.split:
        # Checked from the id alone, so a dev command never opens a test run's files.
        parser.error(f"{existing} is not a {args.split} run")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    limits = {
        "--tpm": args.tpm,
        "--rpd": args.rpd,
        "--max-requests": args.max_requests,
        "--stop-after-errors": args.stop_after_errors,
    }
    given = [flag for flag, value in limits.items() if value is not None]
    full_run = (
        RUN_ID.fullmatch(args.resume).group(2) == MODE_FULL
        if args.resume
        else not (args.summarize or args.retrieval_only)
    )
    if given and not full_run:
        parser.error(f"{', '.join(given)}: only for full-mode runs")
    if any(limits[flag] < 1 for flag in given):
        parser.error(f"{', '.join(given)} must be at least 1")
    if args.split == "test":
        if args.out is None:
            parser.error("--split test needs --out <folder outside the repository>")
        if inside_repository(args.out):
            parser.error(f"{args.out} is inside the repository; test runs are written outside it")
    # 2. The shared gate (test: path checks, then the typed confirmation).
    try:
        path = authorize_split(args.split, args.file)
    except ValueError as exc:
        parser.error(str(exc))
    except ConfirmationRefused as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 2
    out_root = Path(os.path.realpath(args.out)) if args.out else REPORTS_DIR
    backends = backends or Backends()
    if retriever_factory is not None:
        backends = replace(backends, retriever=retriever_factory)
    MASKS.start()  # a resume continues the run's own counts (run_or_resume)

    try:
        if args.summarize:
            return summarize(out_root / args.summarize, args.split)
        return run_or_resume(args, path, out_root, backends)
    except RunError as exc:
        say(f"Error: {exc}")
        return 1


def summarize(run_dir: Path, split: str) -> int:
    """Rebuild the summary from results.jsonl: no model, no index, no dataset."""
    run = load_run(run_dir, split)
    rows, lines, partial = load_results(run_dir / RESULTS_FILE)
    if partial:
        print(f"Note: ignored an incomplete last line ({partial} bytes)", file=sys.stderr)
    if split == "test":
        log_test_run("summarize", run)
    secrets = get_settings().secret_values()
    print(write_summary(run_dir, run, rows, secrets, parse_lines(lines)))
    return 0


def open_full_mode(settings: Settings, args: argparse.Namespace, backends: Backends) -> FullMode:
    """Create the LLM provider first, so a missing key fails before anything is written."""
    from app.llm.provider import LLMError

    backends.logging(settings)
    try:
        llm = backends.llm(settings)
    except LLMError as exc:
        info = sanitize_provider_error(str(exc), max_retries=settings.llm_max_retries)
        raise RunError(f"cannot create the LLM provider: {describe_error(info)}") from None
    limits = Limits(
        tpm=args.tpm or DEFAULT_TPM,
        rpd=args.rpd or DEFAULT_RPD,
        max_requests=args.max_requests,
        output_tokens=settings.llm_max_completion_tokens,
    )
    return FullMode(
        llm=llm,
        limits=limits,
        stop_after_errors=args.stop_after_errors or DEFAULT_STOP_AFTER_ERRORS,
        backends=backends,
    )


def _valid_date(value: object) -> bool:
    try:
        date.fromisoformat(str(value))
    except ValueError:
        return False
    return value is not None


def _close(llm: object) -> None:
    close = getattr(llm, "close", None)
    if close is not None:
        close()


def retrieval_overrides(settings: Settings, args: argparse.Namespace) -> Settings:
    """--retrieval-mode / --rerank for this invocation; the fingerprint records them."""
    update: dict = {}
    if getattr(args, "retrieval_mode", None):
        update["retrieval_mode"] = args.retrieval_mode
    if getattr(args, "rerank", False):
        update["retrieval_rerank"] = True
    return settings.model_copy(update=update) if update else settings


def run_or_resume(args: argparse.Namespace, path: Path, out_root: Path, backends: Backends) -> int:
    settings = retrieval_overrides(get_settings(), args)
    try:
        chunks, chunk_source = current_chunks(settings)
    except GoldIndexError as exc:
        raise RunError(f"cannot load the current chunk files: {exc}") from None
    if not path.is_file():
        raise RunError(f"{path} not found")
    report = validate_file(
        path, args.split, lambda: (set(chunks), chunk_source), lambda: source_doc_ids(settings)
    )
    if report.errors:
        raise RunError(
            f"{len(report.errors)} validation error(s); see `python -m eval.dataset "
            f"--split {args.split}`. Nothing was run."
        )
    records = {r.id: r for r in report.records}
    secrets = settings.secret_values()

    if args.resume:
        run_dir = out_root / args.resume
        run = load_run(run_dir, args.split)
        current = fingerprint(
            settings,
            mode=run["mode"],
            split=args.split,
            dataset_sha256=report.sha256,
            selection=run["fingerprint"]["selection"],
        )
        changed = fingerprint_diff(run["fingerprint"], current)
        if changed:
            raise RunError("cannot resume, changed since the run started: " + ", ".join(changed))
        if run["mode"] == MODE_FULL and not _valid_date(run.get("today")):
            raise RunError(
                "run.json has no valid `today`; a resume would change the date the answers "
                "use, so it was not resumed"
            )
        MASKS.start(run.get("redaction"))
        full = open_full_mode(settings, args, backends) if run["mode"] == MODE_FULL else None
        try:
            rows, lines, partial = load_results(run_dir / RESULTS_FILE)
            if partial:  # drop the line a crash left half-written, keep every complete one
                data = b"".join(line + b"\n" for line in lines)
                tmp = run_dir / (RESULTS_FILE + ".tmp")
                tmp.write_bytes(data)
                replace_file(tmp, run_dir / RESULTS_FILE)
                run.setdefault("repairs", []).append(
                    {"at": _now(), "dropped_incomplete_line_bytes": partial}
                )
            if full is not None:
                run["pacing"] = {
                    **full.limits.as_dict(),
                    "stop_after_errors": full.stop_after_errors,
                }
            if args.split == "test":
                log_test_run("resume", run)
            return execute(run_dir, run, records, settings, backends.retriever, full)
        finally:
            if full is not None:
                _close(full.llm)

    selection = select(report.records, args.ids, args.limit)
    mode = MODE_RETRIEVAL if args.retrieval_only else MODE_FULL
    full = open_full_mode(settings, args, backends) if mode == MODE_FULL else None
    try:
        run_id, run_dir = new_run_dir(out_root, args.split, mode)
        shown = path.resolve()
        shown = (
            shown.relative_to(PROJECT_ROOT).as_posix()
            if shown.is_relative_to(PROJECT_ROOT)
            else str(shown)
        )
        fp = fingerprint(
            settings, mode=mode, split=args.split, dataset_sha256=report.sha256, selection=selection
        )
        recorded = (
            RECORDED_SETTINGS
            + (RECORDED_RERANKER_SETTINGS if settings.retrieval_rerank else ())
            + (RECORDED_LLM_SETTINGS if full is not None else ())
        )
        run = {
            "run_id": run_id,
            "mode": mode,
            "split": args.split,
            "status": "running",
            "status_reason": None,
            "created_at": _now(),
            "updated_at": _now(),
            "commit": _git_commit(),
            "dataset": {"file": shown, "sha256": report.sha256, "records": len(report.records)},
            "settings": {key: getattr(settings, key) for key in recorded},
            "fingerprint": fp,
            "fingerprint_sha256": _sha256_bytes(json.dumps(fp, sort_keys=True).encode()),
            "counts": {"selected": len(selection), "completed": 0},
            "repairs": [],
        }
        if full is not None:
            # Read from the clock once, here; every later segment reuses this value.
            run["today"] = backends.today().isoformat()
            run["pacing"] = {**full.limits.as_dict(), "stop_after_errors": full.stop_after_errors}
        write_run(run_dir, run, secrets)
        if args.split == "test":
            log_test_run("start", run)
        return execute(run_dir, run, records, settings, backends.retriever, full)
    finally:
        if full is not None:
            _close(full.llm)


if __name__ == "__main__":
    raise SystemExit(main())
