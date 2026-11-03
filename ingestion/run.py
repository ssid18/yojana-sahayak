"""Ingestion CLI. Steps run sequentially in one process.

    python -m ingestion.run download [--doc ID ...]      # one attempt per document
    python -m ingestion.run register-manual --doc ID      # after a manual download
    python -m ingestion.run parse [--doc ID ...] [--include-hold]
                                    # parse + quality gate + report; approved docs only
                                    # unless --include-hold (status is never changed)

Nothing is indexed here; indexing is added in step 3.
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
    if not passed:
        shutil.copy2(record.raw_path(settings.raw_dir), target / f"{record.doc_id}.pdf")
        (target / "reason.json").write_text(
            json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return str(target.relative_to(settings.data_dir.parent))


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
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings)
    if args.command == "download":
        return cmd_download(settings, args.docs)
    if args.command == "register-manual":
        return cmd_register_manual(settings, args.doc)
    command = "parse" + "".join(f" --doc {d}" for d in args.docs or [])
    command += " --include-hold" if args.include_hold else ""
    return cmd_parse(settings, args.docs, args.include_hold, command)


if __name__ == "__main__":
    raise SystemExit(main())
