"""Human labels for the judge spot-check (eval/SCORING.md §6 with its 2026-11-09 amendment).

Files live under eval/reports/human_labels/ (outside every judge run folder, gitignored):
- `<JUDGE_RUN_ID>.jsonl`: blind labels for the §6 sample (one line per record);
- `<JUDGE_RUN_ID>_targeted_h1.jsonl`: the targeted staleness check (outside the status);
- `<JUDGE_RUN_ID>.lock.json`: written once every §6 record is labelled; it pins the
  label files' hashes, and only locked labels are compared with the judge;
- `discarded_review.jsonl`: the reading of discarded model output for H2b / H6, by a
  person or, where a SCORING.md amendment allows it, by an agent (`reader: agent`); never
  shown to the judge, never a metric.

A label line has the judge's own output shapes, so the same checks and the same
comparison apply: {id, labeller, labelled_at, input_sha256, behaviour, citations, note}.
"""

import hashlib
import json
from pathlib import Path

from eval.judge_scoring import label_items

LABELS_DIR = "human_labels"
DISCARDED_REVIEW = "discarded_review.jsonl"
TARGETED_SUFFIX = "_targeted_h1"

READER_HUMAN, READER_AGENT = "human", "agent"
READING_LABELS = {READER_HUMAN: "human reading", READER_AGENT: "agent reading, not human"}

# Judge runs whose human validation was deferred by a dated SCORING.md amendment: run id ->
# the amendment. Their agreement status stays "not yet assessed" and the targeted H1 check
# is dropped; labels collected later can still assess them.
VALIDATION_DEFERRED = {"20261111T100821Z_dev_judge": "SCORING §10, 2026-11-28"}


def reading_label(entry: dict | None) -> str | None:
    """Who read a discarded output; entries written before `reader` existed are human."""
    if not entry:
        return None
    return READING_LABELS[entry.get("reader", READER_HUMAN)]


def labels_dir(reports_root: Path) -> Path:
    return reports_root / LABELS_DIR


def labels_path(reports_root: Path, judge_run_id: str, *, targeted: bool = False) -> Path:
    suffix = TARGETED_SUFFIX if targeted else ""
    return labels_dir(reports_root) / f"{judge_run_id}{suffix}.jsonl"


def lock_path(reports_root: Path, judge_run_id: str) -> Path:
    return labels_dir(reports_root) / f"{judge_run_id}.lock.json"


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def load_labels(path: Path) -> dict[str, dict]:
    """id -> the latest line for it."""
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            out[entry["id"]] = entry
    return out


def append_label(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def write_lock(reports_root: Path, judge_run_id: str, locked_at: str) -> dict:
    lock = {
        "judge_run_id": judge_run_id,
        "labels_sha256": _sha256(labels_path(reports_root, judge_run_id)),
        "targeted_sha256": _sha256(labels_path(reports_root, judge_run_id, targeted=True)),
        "locked_at": locked_at,
    }
    path = lock_path(reports_root, judge_run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8", newline="\n")
    return lock


def locked_labels(reports_root: Path, judge_run_id: str) -> dict | None:
    """The §6 and targeted labels, only if locked and unchanged since; else None."""
    path = lock_path(reports_root, judge_run_id)
    if not path.exists():
        return None
    lock = json.loads(path.read_text(encoding="utf-8"))
    main = labels_path(reports_root, judge_run_id)
    targeted = labels_path(reports_root, judge_run_id, targeted=True)
    if lock["labels_sha256"] != _sha256(main) or lock["targeted_sha256"] != _sha256(targeted):
        return None
    return {"lock": lock, "sample": load_labels(main), "targeted": load_labels(targeted)}


def entry_items(entry: dict) -> dict:
    """Comparable items from one human label line."""
    citations = {int(i): out for i, out in (entry.get("citations") or {}).items()}
    return label_items(entry["id"], entry["behaviour"], citations)
