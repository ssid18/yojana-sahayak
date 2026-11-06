"""Evaluation runner. Retrieval-only mode: no LLM calls.

    uv run python -m eval.run_eval --retrieval-only                      # every dev record
    uv run python -m eval.run_eval --retrieval-only --ids d031,d070      # or --limit 5
    uv run python -m eval.run_eval --resume <run_id>
    uv run python -m eval.run_eval --summarize <run_id>                  # no model, no index
    uv run python -m eval.run_eval --retrieval-only --split test --file <path> --out <dir>

For each record the pipeline's retrieval runs twice on one query embedding: once as the
answer path runs it (the final set given to the LLM, `retrieval_top_k` passages) and once
with top_k=10 for Recall@5 / MRR@10. Metric definitions: eval/metrics.py and
eval/SCORING.md §4.

Run folder (dev: eval/reports/<run_id>/; test: under --out, outside the repository):
- run.json: fingerprint, recorded settings, status (running / complete / partial);
- results.jsonl: one line per record, appended and flushed to disk as each one finishes;
- summary.json, summary.md: rebuilt from results.jsonl (also by --summarize). They hold no
  timestamps, so rebuilding them reproduces the same bytes; run.json records the times.

--resume continues an interrupted run only if its fingerprint is unchanged: dataset,
record selection, source code, retrieval settings, metric cut-offs and index files.
--split test passes the shared gate (eval.dataset.authorize_split) before anything is
loaded or read, needs --out outside the repository, and adds one content-free line to
eval/reports/test_runs.log. Full mode (answer generation) is not implemented yet.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from contextlib import ExitStack
from datetime import UTC, datetime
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
from eval.metrics import MRR_K, RECALL_K, exclusion, record_metrics, summarize_retrieval
from eval.progress import quiet_progress_bars

REPORTS_DIR = EVAL_DIR / "reports"
TEST_RUNS_LOG = REPORTS_DIR / "test_runs.log"
RUN_FILE, RESULTS_FILE = "run.json", "results.jsonl"
SUMMARY_JSON, SUMMARY_MD = "summary.json", "summary.md"
MODE_RETRIEVAL = "retrieval_only"
RUN_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z_(dev|test)_[a-z_]+(-[0-9]+)?")
# Explicit allow-lists, never a settings dump, so secrets cannot reach a run file.
FINGERPRINT_SETTINGS = (
    "retrieval_top_k",
    "retrieval_per_scheme_k",
    "retrieval_min_per_scheme",
    "embedding_model",
    "embedding_revision",
    "embedding_device",
    "qdrant_collection",
)
RECORDED_SETTINGS = (*FINGERPRINT_SETTINGS, "embedding_batch_size")
# Source code that can change results; run folders under eval/reports are not code.
CODE_DIRS = ("app", "eval", "ingestion")
CODE_SUFFIXES = {".py", ".md"}

# (settings, indexed scheme_ids, exit stack) -> object with .retrieve(question, top_k=None)
RetrieverFactory = Callable[[Settings, list[str], ExitStack], object]


class RunError(RuntimeError):
    """A run cannot be started, resumed or summarised as asked."""


# ---------------------------------------------------------------- small helpers


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes()) if path.exists() else "missing"


def _guard_secrets(text: str, secrets: list[str], name: str) -> None:
    if any(secret and secret in text for secret in secrets):
        raise RunError(f"refusing to write a configured secret to {name}")


def write_json(path: Path, data: dict, secrets: list[str]) -> None:
    """Atomic write (temp file + replace)."""
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    _guard_secrets(text, secrets, path.name)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def append_result(path: Path, row: dict, secrets: list[str]) -> None:
    """One line per record, flushed and synced so a crash loses at most the line in progress."""
    line = json.dumps(row, ensure_ascii=False) + "\n"
    _guard_secrets(line, secrets, path.name)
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
    """sha256 over the source files that can change results (tracked or not)."""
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
                digest.update(f"{rel.as_posix()}\n{_sha256_file(path)}\n".encode())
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


def fingerprint(
    settings: Settings, *, mode: str, split: str, dataset_sha256: str, selection: list[str]
) -> dict:
    from ingestion.chunk import CHUNKER_VERSION

    return {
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
        "code_sha256": code_fingerprint(),
    }


# ---------------------------------------------------------------- retrieval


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
    """The pipeline's own DenseRetriever over BGE-M3 and the local Qdrant store."""
    from app.embeddings.bge_m3 import BGEM3Embedder
    from app.retrieval.dense import DenseRetriever
    from app.vectorstore import open_client

    print("Loading embedding model…", file=sys.stderr)
    with quiet_progress_bars():
        embedder = CachedEmbedder(BGEM3Embedder(settings))
        embedder.inner.embed_query("warm-up")  # the first call is slow; keep it out of timings
    client = stack.enter_context(open_client(settings))
    return DenseRetriever(client, embedder, settings, indexed)


def retrieval_row(record: EvalQuestion, pipeline: object, ranked: object) -> dict:
    """One results.jsonl line: the record's labels, both retrieval lists and the metrics."""
    ranked_items = [
        {"chunk_id": c.chunk_id, "scheme_id": c.scheme_id, "score": round(c.score, 6)}
        for c in ranked.chunks[:MRR_K]
    ]
    context = [c.chunk_id for c in pipeline.chunks]
    gold = record.gold_chunk_ids
    return {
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
        "completed_at": _now(),
    }


# ---------------------------------------------------------------- summary


def build_summary(run: dict, rows: dict[str, dict]) -> dict:
    selection = run["fingerprint"]["selection"]
    present = [rows[i] for i in selection if i in rows]
    return {
        "run_id": run["run_id"],
        "mode": run["mode"],
        "split": run["split"],
        "status": run["status"],
        "status_reason": run.get("status_reason"),
        "dataset_sha256": run["fingerprint"]["dataset_sha256"],
        "records": {
            "selected": len(selection),
            "completed": len(present),
            "missing": [i for i in selection if i not in rows],
        },
        "retrieval": summarize_retrieval(present),
    }


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _block_row(name: str, block: dict) -> str:
    complete = block["evidence_complete"]
    return (
        f"| {name} | {block['n']} | {_pct(block['recall_at_5'])} | {_num(block['mrr_at_10'])} "
        f"| {_pct(block['gold_in_context'])} | {_pct(complete['value'])} (n={complete['n']}) |"
    )


def render_summary(summary: dict) -> str:
    r = summary["retrieval"]
    records = summary["records"]
    head = (
        "| Group | n | Recall@5 | MRR@10 | Gold in context | Evidence completeness (gold_mode all) |\n"
        "|---|---|---|---|---|---|"
    )
    out = [
        f"# Eval run {summary['run_id']}",
        "",
        f"Mode: {summary['mode']} (no LLM calls) · split: {summary['split']} · "
        f"status: {summary['status']}"
        + (f" ({summary['status_reason']})" if summary.get("status_reason") else "")
        + f" · records: {records['completed']}/{records['selected']}",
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
    if records["missing"]:
        out += ["", f"Not run yet: {', '.join(records['missing'])}"]
    return "\n".join(out) + "\n"


def write_summary(run_dir: Path, run: dict, rows: dict[str, dict], secrets: list[str]) -> str:
    summary = build_summary(run, rows)
    write_json(run_dir / SUMMARY_JSON, summary, secrets)
    text = render_summary(summary)
    _guard_secrets(text, secrets, SUMMARY_MD)
    (run_dir / SUMMARY_MD).write_text(text, encoding="utf-8", newline="\n")
    return text


# ---------------------------------------------------------------- run


def log_test_run(event: str, run: dict) -> None:
    """One content-free line per test-split access: no paths, questions or results."""
    TEST_RUNS_LOG.parent.mkdir(parents=True, exist_ok=True)
    line = (
        f"{_now()} event={event} run_id={run['run_id']} mode={run['mode']} "
        f"commit={run['commit']} records={len(run['fingerprint']['selection'])}\n"
    )
    with TEST_RUNS_LOG.open("a", encoding="utf-8", newline="\n") as f:
        f.write(line)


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


def execute(
    run_dir: Path,
    run: dict,
    records: dict[str, EvalQuestion],
    settings: Settings,
    factory: RetrieverFactory,
) -> int:
    """Run every selected record that has no result yet; always leaves run.json and the
    summary consistent with results.jsonl, also on errors and Ctrl-C."""
    secrets = settings.secret_values()
    results = run_dir / RESULTS_FILE
    rows, _, _ = load_results(results)
    todo = [records[i] for i in run["fingerprint"]["selection"] if i not in rows]
    run.update(status="running", status_reason=None, updated_at=_now())
    write_json(run_dir / RUN_FILE, run, secrets)
    exit_code, reason = 0, None
    try:
        if todo:
            with ExitStack() as stack:
                retriever = factory(settings, indexed_schemes(settings), stack)
                for n, record in enumerate(todo, 1):
                    with quiet_progress_bars():
                        pipeline = retriever.retrieve(record.question)
                        ranked = retriever.retrieve(record.question, top_k=MRR_K)
                    append_result(results, retrieval_row(record, pipeline, ranked), secrets)
                    print(f"[{n}/{len(todo)}] {record.id}", file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        exit_code, reason = 130, "interrupted"
    except Exception as exc:
        exit_code, reason = 1, f"error: {type(exc).__name__}"
        raise
    finally:
        rows, _, _ = load_results(results)
        done = sum(1 for i in run["fingerprint"]["selection"] if i in rows)
        complete = done == len(run["fingerprint"]["selection"]) and reason is None
        run.update(
            status="complete" if complete else "partial",
            status_reason=None if complete else reason,
            updated_at=_now(),
            counts={"selected": len(run["fingerprint"]["selection"]), "completed": done},
        )
        write_json(run_dir / RUN_FILE, run, secrets)
        text = write_summary(run_dir, run, rows, secrets)
    print(text)
    print(f"Run folder: {run_dir}", file=sys.stderr)
    return exit_code


def main(
    argv: list[str] | None = None, *, retriever_factory: RetrieverFactory | None = None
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
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--resume", metavar="RUN_ID")
    action.add_argument("--summarize", metavar="RUN_ID")
    args = parser.parse_args(argv)

    # 1. Arguments and paths only: nothing is opened yet.
    existing = args.resume or args.summarize
    if existing and (args.ids or args.limit is not None):
        parser.error("--ids and --limit apply to new runs only")
    if existing and not RUN_ID.fullmatch(existing):
        parser.error(f"not a run id: {existing!r}")
    if existing and RUN_ID.fullmatch(existing).group(1) != args.split:
        # Checked from the id alone, so a dev command never opens a test run's files.
        parser.error(f"{existing} is not a {args.split} run")
    if not existing and not args.retrieval_only:
        parser.error("full mode (answer generation) is not implemented yet: use --retrieval-only")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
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

    try:
        if args.summarize:
            return summarize(out_root / args.summarize, args.split)
        return run_or_resume(args, path, out_root, retriever_factory or make_retriever)
    except RunError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def summarize(run_dir: Path, split: str) -> int:
    """Rebuild the summary from results.jsonl: no model, no index, no dataset."""
    run = load_run(run_dir, split)
    rows, _, partial = load_results(run_dir / RESULTS_FILE)
    if partial:
        print(f"Note: ignored an incomplete last line ({partial} bytes)", file=sys.stderr)
    if split == "test":
        log_test_run("summarize", run)
    print(write_summary(run_dir, run, rows, get_settings().secret_values()))
    return 0


def run_or_resume(
    args: argparse.Namespace, path: Path, out_root: Path, factory: RetrieverFactory
) -> int:
    settings = get_settings()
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
        rows, lines, partial = load_results(run_dir / RESULTS_FILE)
        if partial:  # drop the line a crash left half-written, keep every complete one
            data = b"".join(line + b"\n" for line in lines)
            tmp = run_dir / (RESULTS_FILE + ".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, run_dir / RESULTS_FILE)
            run.setdefault("repairs", []).append(
                {"at": _now(), "dropped_incomplete_line_bytes": partial}
            )
        if args.split == "test":
            log_test_run("resume", run)
        return execute(run_dir, run, records, settings, factory)

    selection = select(report.records, args.ids, args.limit)
    mode = MODE_RETRIEVAL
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
        "settings": {key: getattr(settings, key) for key in RECORDED_SETTINGS},
        "fingerprint": fp,
        "fingerprint_sha256": _sha256_bytes(json.dumps(fp, sort_keys=True).encode()),
        "counts": {"selected": len(selection), "completed": 0},
        "repairs": [],
    }
    write_json(run_dir / RUN_FILE, run, secrets)
    if args.split == "test":
        log_test_run("start", run)
    return execute(run_dir, run, records, settings, factory)


if __name__ == "__main__":
    raise SystemExit(main())
