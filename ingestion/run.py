"""Ingestion CLI. Steps run sequentially in one process.

python -m ingestion.run download [--doc ID ...]      # one attempt per document
python -m ingestion.run register-manual --doc ID      # after a manual download
python -m ingestion.run parse [--doc ID ...] [--include-hold]
                                # parse + quality gate + report; approved docs only
                                # unless --include-hold (status is never changed)

python -m ingestion.run chunk [--doc ID ...]          # dry run: chunks + report only
python -m ingestion.run fetch-model                   # BGE-M3 weights, pinned revision
python -m ingestion.run fetch-model --reranker        # bge-reranker-v2-m3, pinned revision
python -m ingestion.run index [--doc ID ...] [--rechunk]  # embed + write Qdrant
python -m ingestion.run verify [--doc ID ...]         # read-only index checks
"""

import argparse
import json
import shutil
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from app.config import Settings, get_settings
from app.logging_config import configure_logging, get_logger
from ingestion.chunk import (
    CHUNKER_VERSION,
    ChunkSettings,
    TokenCounter,
    chunk_document,
    normalize_document,
    validate_chunks,
)
from ingestion.chunk_report import (
    GATE_FILE,
    GatedInputError,
    compute_stats,
    fold_entries,
    load_gated,
    overflow_entries,
    pick_samples,
    previous_stats,
    render_markdown,
    write_chunks,
)
from ingestion.download import (
    DownloadError,
    download_source,
    load_meta,
    make_client,
    register_manual,
    sha256_file,
)
from ingestion.manifest import hash_owners, load_manifest, planned_version
from ingestion.parse import DEFAULT_PARSERS, PageParser, parse_pdf
from ingestion.quality_gate import GateContext, GateThresholds, Issue, duplicate_owners, run_gate
from ingestion.report import DocReport, RunReport, write_report
from ingestion.sources import SourceRecord, load_sources

log = get_logger(__name__)


def _select(records: list[SourceRecord], doc_ids: Sequence[str] | None) -> list[SourceRecord]:
    if not doc_ids:
        return records
    known = {r.doc_id for r in records}
    unknown = sorted(set(doc_ids) - known)
    if unknown:
        raise SystemExit(f"Unknown doc_id(s): {', '.join(unknown)}")
    return [r for r in records if r.doc_id in set(doc_ids)]


def _reset_dir(path: Path, data_dir: Path) -> None:
    """Remove a generated output directory (only ever inside data_dir)."""
    if path.exists():
        path.resolve().relative_to(data_dir.resolve())  # raises if outside data_dir
        shutil.rmtree(path)


# ---------------------------------------------------------------- download


def cmd_download(settings: Settings, doc_ids: Sequence[str] | None) -> int:
    records = _select(load_sources(settings.sources_csv), doc_ids)
    failures = 0
    with make_client(settings) as client:
        for record in records:
            try:
                meta = download_source(record, settings.raw_dir, client, settings.download_max_mb)
                log.info(
                    "downloaded",
                    doc_id=record.doc_id,
                    bytes=meta.size_bytes,
                    final_url=meta.final_url,
                )
            except DownloadError as exc:
                failures += 1
                log.error("download_failed", doc_id=record.doc_id, reason=exc.reason)
                print(f"\n[MANUAL DOWNLOAD NEEDED] {exc}\n", file=sys.stderr)
    return 1 if failures else 0


def cmd_register_manual(settings: Settings, doc_id: str) -> int:
    (record,) = _select(load_sources(settings.sources_csv), [doc_id])
    try:
        meta = register_manual(record, settings.raw_dir)
    except DownloadError as exc:
        log.error("register_manual_failed", doc_id=doc_id, reason=exc.reason)
        print(f"\n[NOT REGISTERED] {exc}\n", file=sys.stderr)
        return 1
    log.info("registered_manual_download", doc_id=doc_id, bytes=meta.size_bytes)
    return 0


# ---------------------------------------------------------------- parse + gate


def _write_outputs(
    settings: Settings, record: SourceRecord, version: int, report: DocReport, outcome
) -> str:  # noqa: ANN001
    processed = settings.processed_dir / record.doc_id / f"v{version}"
    quarantined = settings.quarantine_dir / record.doc_id / f"v{version}"
    passed = report.gate is not None and report.gate.passed

    target, stale = (processed, quarantined) if passed else (quarantined, processed)
    _reset_dir(stale, settings.data_dir)
    _reset_dir(target, settings.data_dir)
    target.mkdir(parents=True)

    if outcome.document is not None:
        (target / "parsed.json").write_text(
            outcome.document.model_dump_json(indent=2), encoding="utf-8"
        )
    report_json = json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False)
    if passed:
        # Chunking/indexing only accept a version whose gate.json matches the file on disk.
        (target / GATE_FILE).write_text(report_json, encoding="utf-8")
    else:
        shutil.copy2(record.raw_path(settings.raw_dir), target / f"{record.doc_id}.pdf")
        (target / "reason.json").write_text(report_json, encoding="utf-8")
    return str(target.relative_to(settings.data_dir.parent))


def _previous_docling_output(
    settings: Settings, record: SourceRecord, version: int, content_hash: str
) -> Path | None:
    """The existing processed output for this version, if it is a gate-passed Docling
    parse of exactly this file."""
    version_dir = settings.processed_dir / record.doc_id / f"v{version}"
    gate_path, parsed_path = version_dir / GATE_FILE, version_dir / "parsed.json"
    if not (gate_path.exists() and parsed_path.exists()):
        return None
    try:
        previous = DocReport.model_validate_json(gate_path.read_text(encoding="utf-8"))
        parser = json.loads(parsed_path.read_text(encoding="utf-8")).get("parser")
    except (ValueError, OSError):
        return None
    if previous.content_hash == content_hash and parser == "docling":
        return version_dir
    return None


def parse_documents(
    settings: Settings,
    records: list[SourceRecord],
    parsers: Sequence[PageParser] = DEFAULT_PARSERS,
) -> list[DocReport]:
    thresholds = GateThresholds.from_settings(settings)
    manifest_rows = load_manifest(settings.manifest_csv)

    # Hash every downloaded file first, so duplicates within this run are caught too.
    metas = {r.doc_id: load_meta(r, settings.raw_dir) for r in records}
    file_hashes = {
        r.doc_id: sha256_file(r.raw_path(settings.raw_dir))
        for r in records
        if metas[r.doc_id] is not None and r.raw_path(settings.raw_dir).exists()
    }
    owners = hash_owners(manifest_rows)
    for doc_id, content_hash in file_hashes.items():
        owners.setdefault(content_hash, set()).add(doc_id)

    reports: list[DocReport] = []
    for record in records:
        base = {
            "doc_id": record.doc_id,
            "scheme_id": record.scheme_id,
            "doc_type": record.doc_type,
            "source_status": record.status,
        }
        meta = metas[record.doc_id]
        if meta is None or record.doc_id not in file_hashes:
            reports.append(
                DocReport(
                    **base,
                    outcome="not_downloaded",
                    note="No downloaded file / download record; run download or register-manual.",
                )
            )
            continue

        content_hash = file_hashes[record.doc_id]
        version, unchanged = planned_version(manifest_rows, record.doc_id, content_hash)
        download = meta.model_dump(mode="json")
        if unchanged:
            reports.append(
                DocReport(
                    **base,
                    outcome="unchanged",
                    version=version,
                    content_hash=content_hash,
                    download=download,
                    note="Same content_hash as the current indexed version; skipped.",
                )
            )
            continue

        started = time.perf_counter()
        log.info("parsing", doc_id=record.doc_id, version=version)
        outcome = parse_pdf(
            record.raw_path(settings.raw_dir),
            record.doc_id,
            record.ocr,
            settings.docling_timeout_s,
            parsers,
        )
        ctx = GateContext(
            source=record,
            metadata={
                "doc_id": record.doc_id,
                "scheme_id": record.scheme_id,
                "version": version,
                "source_url": record.source_url,
                "downloaded_at": meta.downloaded_at.isoformat(),
                "content_hash": content_hash,
            },
            other_owners_of_hash=duplicate_owners(content_hash, record.doc_id, owners),
            thresholds=thresholds,
        )
        gate = run_gate(outcome, ctx)
        if content_hash != meta.content_hash:
            gate.hard_failures.append(
                Issue(
                    code="file_changed_since_download",
                    message="File on disk differs from its download record; re-download or re-register it.",
                )
            )
            gate.passed = False

        report = DocReport(
            **base,
            outcome=("passed_with_warnings" if gate.warnings else "passed")
            if gate.passed
            else "quarantined",
            version=version,
            content_hash=content_hash,
            download=download,
            pdf_metadata=outcome.document.pdf_metadata if outcome.document else {},
            parser_errors=outcome.errors,
            gate=gate,
            elapsed_s=round(time.perf_counter() - started, 1),
        )
        new_parser = outcome.document.parser if outcome.document else None
        previous = (
            None
            if new_parser == "docling"
            else _previous_docling_output(settings, record, version, content_hash)
        )
        if previous is not None:
            # Never replace a good Docling parse of the same file with a worse one.
            what = "fell back to PyMuPDF" if new_parser else "failed"
            gate.warnings.append(
                Issue(
                    code="kept_previous_docling",
                    message=f"Re-parse {what}; the previous successful Docling parse of the same file "
                    "was kept unchanged. Re-run parse when the machine is less loaded.",
                )
            )
            report.outcome = "kept_previous_docling"
            report.output_path = str(previous.relative_to(settings.data_dir.parent))
        else:
            report.output_path = _write_outputs(settings, record, version, report, outcome)
        log.info(
            "gate_result",
            doc_id=record.doc_id,
            outcome=report.outcome,
            hard=[i.code for i in gate.hard_failures],
            warnings=[i.code for i in gate.warnings],
        )
        reports.append(report)
    return reports


def select_for_parse(
    records: list[SourceRecord], doc_ids: Sequence[str] | None, include_hold: bool
) -> list[SourceRecord]:
    """Approved documents only, unless include_hold. Never changes a document's status."""
    selected = _select(records, doc_ids)
    if include_hold:
        return selected
    held = [r.doc_id for r in selected if r.status != "approved"]
    if doc_ids and held:
        raise SystemExit(
            f"On hold: {', '.join(held)}. Add --include-hold to parse held documents "
            "for review (their status in sources.csv is not changed)."
        )
    return [r for r in selected if r.status == "approved"]


def cmd_parse(
    settings: Settings,
    doc_ids: Sequence[str] | None,
    include_hold: bool,
    command: str,
    parsers: Sequence[PageParser] = DEFAULT_PARSERS,
) -> int:
    started = datetime.now(UTC)
    records = select_for_parse(load_sources(settings.sources_csv), doc_ids, include_hold)
    docs = parse_documents(settings, records, parsers)
    report = RunReport(
        run_id=started.strftime("%Y%m%dT%H%M%SZ"),
        started_at=started,
        finished_at=datetime.now(UTC),
        command=command,
        include_hold=include_hold,
        thresholds=GateThresholds.from_settings(settings).model_dump(),
        docs=docs,
    )
    json_path, md_path = write_report(report, settings.reports_dir)
    print(f"Report: {md_path}\n        {json_path}")
    return 1 if any(d.outcome == "quarantined" for d in docs) else 0


# ---------------------------------------------------------------- chunk (dry run)


def cmd_chunk(
    settings: Settings, doc_ids: Sequence[str] | None, count: TokenCounter | None = None
) -> int:
    """Chunk approved, gate-passed documents and report. No embedding, no Qdrant."""
    if count is None:
        from app.embeddings.bge_m3 import load_token_counter  # downloads tokenizer.json only

        count = load_token_counter(settings)
    cfg = ChunkSettings.from_settings(settings)
    started = datetime.now(UTC)
    run_id = started.strftime("%Y%m%dT%H%M%SZ")

    previous_run_id, previous = previous_stats(settings.reports_dir)
    stats, samples, errors, normalizations = [], {}, [], []
    overflows, folds = [], []
    for record in select_for_parse(load_sources(settings.sources_csv), doc_ids, include_hold=False):
        try:
            doc, gate, version_dir = load_gated(settings, record)
        except GatedInputError as exc:
            errors.append(str(exc))
            log.error("chunk_skipped", doc_id=record.doc_id, reason=str(exc))
            continue
        normalizations += normalize_document(doc)[1]
        chunks = chunk_document(doc, record, gate.version, count, cfg)
        problems = validate_chunks(doc, record, chunks, count, cfg)
        path = write_chunks(version_dir, chunks)
        stats.append(
            compute_stats(
                doc, gate.version, chunks, problems, str(path.relative_to(settings.data_dir.parent))
            )
        )
        samples[record.doc_id] = pick_samples(chunks)
        overflows += overflow_entries(chunks, cfg.max_tokens)
        folds += fold_entries(chunks)
        log.info("chunked", doc_id=record.doc_id, chunks=len(chunks), problems=len(problems))

    settings_summary = {
        **cfg.model_dump(),
        "tokenizer": f"{settings.embedding_model}@{settings.embedding_revision[:8]}",
    }
    markdown = render_markdown(
        run_id,
        started,
        stats,
        samples,
        errors,
        settings_summary,
        normalizations=normalizations,
        previous=previous,
        previous_run_id=previous_run_id,
        overflows=overflows,
        folds=folds,
    )
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    md_path = settings.reports_dir / f"chunk_{run_id}.md"
    md_path.write_text(markdown, encoding="utf-8")
    (settings.reports_dir / f"chunk_{run_id}.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "chunker_version": CHUNKER_VERSION,
                "settings": settings_summary,
                "errors": errors,
                "normalizations": [n.model_dump() for n in normalizations],
                "overflows": [o.model_dump() for o in overflows],
                "folds": [f.model_dump() for f in folds],
                "docs": [s.model_dump() for s in stats],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Chunk report: {md_path}")
    return 1 if errors or any(s.problems for s in stats) else 0


# ---------------------------------------------------------------- model, index, verify


def _peak_memory_mb() -> float | None:
    """Peak working set on Windows; current RSS elsewhere."""
    try:
        import psutil

        info = psutil.Process().memory_info()
        peak = getattr(info, "peak_wset", None) or getattr(info, "rss", None)
        return round(peak / 2**20, 1) if peak else None
    except Exception:  # noqa: BLE001
        return None


def _dir_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


def cmd_fetch_model(settings: Settings, *, reranker: bool = False) -> int:
    """Download the pinned BGE-M3 weights (no ONNX copy), or with `reranker` the pinned
    bge-reranker-v2-m3 weights, and report size and time."""
    from huggingface_hub.constants import HF_HUB_CACHE

    if reranker:
        from app.retrieval.rerank import RERANKER_FILES as files_to_fetch
        from app.retrieval.rerank import fetch_reranker_weights as fetch

        model = settings.reranker_model
    else:
        from app.embeddings.bge_m3 import WEIGHT_FILES as files_to_fetch
        from app.embeddings.bge_m3 import fetch_weights as fetch

        model = settings.embedding_model
    repo_dir = Path(HF_HUB_CACHE) / f"models--{model.replace('/', '--')}"
    before = _dir_bytes(repo_dir)
    started = time.perf_counter()
    path = fetch(settings)
    elapsed = time.perf_counter() - started
    downloaded = _dir_bytes(repo_dir) - before
    files = {name: (path / name).stat().st_size for name in files_to_fetch}
    print(f"Snapshot: {path}")
    for name, size in files.items():
        print(f"  {name:28s} {size / 1e6:10.1f} MB")
    print(f"Total model files: {sum(files.values()) / 1e9:.3f} GB")
    print(f"Downloaded this run: {downloaded / 1e9:.3f} GB in {elapsed:.0f} s")
    print(f"ONNX files present: {'yes' if list(path.rglob('*onnx*')) else 'no'}")
    return 0


def cmd_index(
    settings: Settings,
    doc_ids: Sequence[str] | None,
    rechunk: bool = False,
    embedder_factory=None,  # noqa: ANN001 — tests pass a fake
    count: TokenCounter | None = None,
) -> int:
    """Embed reviewed chunks of approved documents and write them to Qdrant."""
    from app.vectorstore import ensure_collection, open_client
    from ingestion.embed_index import index_document, index_meta, write_index_meta

    if count is None:
        from app.embeddings.bge_m3 import load_token_counter

        count = load_token_counter(settings)
    cfg = ChunkSettings.from_settings(settings)
    started = datetime.now(UTC)
    run_id = started.strftime("%Y%m%dT%H%M%SZ")
    timings: dict[str, float | None] = {"model_load_s": None}
    holder: dict = {}

    def get_embedder():  # noqa: ANN202 — loaded once, only if a document needs embedding
        if "e" not in holder:
            t0 = time.perf_counter()
            if embedder_factory is not None:
                holder["e"] = embedder_factory()
            else:
                from app.embeddings.bge_m3 import BGEM3Embedder

                holder["e"] = BGEM3Embedder(settings)
            timings["model_load_s"] = round(time.perf_counter() - t0, 1)
            log.info("embedder_loaded", seconds=timings["model_load_s"])
        return holder["e"]

    records = select_for_parse(load_sources(settings.sources_csv), doc_ids, include_hold=False)
    outcomes = []
    with open_client(settings) as client:
        ensure_collection(client, settings)
        for record in records:
            outcome = index_document(settings, record, client, get_embedder, count, cfg, rechunk)
            outcomes.append(outcome)
            log.info(
                "index_doc",
                doc_id=record.doc_id,
                status=outcome.status,
                chunks=outcome.chunks,
                note=outcome.note,
            )
        total_points = client.count(settings.qdrant_collection, exact=True).count
    if "e" in holder:
        e = holder["e"]
        write_index_meta(settings, index_meta(settings, e.model_name, e.revision))

    embed_s = sum(o.embed_s or 0 for o in outcomes)
    embedded = sum(o.chunks for o in outcomes if o.embed_s)
    summary = {
        "run_id": run_id,
        "started_at": started.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
        "command": "index" + (" --rechunk" if rechunk else ""),
        "chunker_version": CHUNKER_VERSION,
        "embedding": f"{settings.embedding_model}@{settings.embedding_revision}",
        "device": settings.embedding_device,
        "batch_size": settings.embedding_batch_size,
        "model_load_s": timings["model_load_s"],
        "embed_total_s": round(embed_s, 1),
        "chunks_embedded": embedded,
        "chunks_per_s": round(embedded / embed_s, 2) if embed_s else None,
        "peak_memory_mb": _peak_memory_mb(),
        "collection_points": total_points,
        "docs": [o.model_dump() for o in outcomes],
    }
    lines = [
        f"# Index run `{run_id}`",
        "",
        *[f"- {k}: {v}" for k, v in summary.items() if k != "docs"],
        "",
        "| doc_id | scheme | v | status | chunks | written | demoted | removed (old chunker) | manifest row | longest input | embed s | chunks/s | note |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for o in outcomes:
        lines.append(
            f"| {o.doc_id} | {o.scheme_id} | {o.version} | {o.status} | {o.chunks} | {o.points_written} "
            f"| {o.demoted} | {o.removed_old_chunker} | {'added' if o.manifest_row_added else '—'} "
            f"| {o.max_input_tokens or '—'} | {o.embed_s or '—'} | {o.chunks_per_s or '—'} | {o.note or ''} |"
        )
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    md_path = settings.reports_dir / f"index_{run_id}.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (settings.reports_dir / f"index_{run_id}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Index report: {md_path}")
    return 1 if any(o.status == "failed" for o in outcomes) else 0


def cmd_verify(
    settings: Settings, doc_ids: Sequence[str] | None, count: TokenCounter | None = None
) -> int:
    """Read-only checks of the index; exit 1 on any problem."""
    from app.vectorstore import open_client
    from ingestion.verify_index import verify_index

    if count is None:
        from app.embeddings.bge_m3 import load_token_counter

        count = load_token_counter(settings)
    cfg = ChunkSettings.from_settings(settings)
    records = select_for_parse(load_sources(settings.sources_csv), doc_ids, include_hold=False)
    with open_client(settings) as client:
        result = verify_index(settings, client, records, count, cfg)
    print(f"Collection points: {result.collection_points}")
    for d in result.docs:
        status = "OK" if not d.problems else f"{len(d.problems)} PROBLEM(S)"
        print(
            f"{d.doc_id:36s} {d.scheme_id:9s} manifest v{d.manifest_version} "
            f"expected {d.expected_chunks:4d} current {d.points_current:4d} "
            f"total {d.points_total:4d}  {status}"
        )
        for p in d.problems[:20]:
            print(f"    - {p}")
    for p in result.problems:
        print(f"GLOBAL: {p}")
    print("VERIFY PASSED" if result.ok else "VERIFY FAILED")
    return 0 if result.ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ingestion.run",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("download", "parse"):
        p = sub.add_parser(name)
        p.add_argument("--doc", action="append", dest="docs", help="limit to doc_id (repeatable)")
    sub.choices["parse"].add_argument(
        "--include-hold",
        action="store_true",
        help="also parse documents with status=hold, for review only (status is not changed)",
    )
    manual = sub.add_parser("register-manual")
    manual.add_argument("--doc", required=True)
    chunk = sub.add_parser("chunk", help="dry run: chunk approved documents, no embedding/Qdrant")
    chunk.add_argument("--doc", action="append", dest="docs", help="limit to doc_id (repeatable)")
    fetch_model = sub.add_parser(
        "fetch-model", help="download the pinned BGE-M3 weights (no ONNX copy)"
    )
    fetch_model.add_argument(
        "--reranker", action="store_true", help="download the pinned reranker weights instead"
    )
    index = sub.add_parser("index", help="embed reviewed chunks and write them to Qdrant")
    index.add_argument("--doc", action="append", dest="docs", help="limit to doc_id (repeatable)")
    index.add_argument(
        "--rechunk",
        action="store_true",
        help="re-index an unchanged version after a chunker_version change",
    )
    verify = sub.add_parser("verify", help="read-only checks of the Qdrant index")
    verify.add_argument("--doc", action="append", dest="docs", help="limit to doc_id (repeatable)")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings)
    if args.command == "download":
        return cmd_download(settings, args.docs)
    if args.command == "register-manual":
        return cmd_register_manual(settings, args.doc)
    if args.command == "chunk":
        return cmd_chunk(settings, args.docs)
    if args.command == "fetch-model":
        return cmd_fetch_model(settings, reranker=args.reranker)
    if args.command == "index":
        return cmd_index(settings, args.docs, rechunk=args.rechunk)
    if args.command == "verify":
        return cmd_verify(settings, args.docs)
    command = "parse" + "".join(f" --doc {d}" for d in args.docs or [])
    command += " --include-hold" if args.include_hold else ""
    return cmd_parse(settings, args.docs, args.include_hold, command)


if __name__ == "__main__":
    raise SystemExit(main())
