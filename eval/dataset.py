"""Evaluation dataset: record model, JSON Schema and validator.

    uv run python -m eval.dataset                         # validate eval/dev.jsonl
    uv run python -m eval.dataset --split test --file P   # the test set lives outside the repo
    uv run python -m eval.dataset --write-schema          # regenerate eval/schema.json

Rules follow eval/SCORING.md (§1a field requirements, §3 gold labels). Validation is
read-only: it never changes, normalises or rewrites a record and never picks gold labels.
Gold chunk_ids are checked against the reviewed chunk files of the current document
versions (`chunks_c<CHUNKER_VERSION>.json`): no Qdrant, no embedding model.
expected_source_docs are checked against the doc_ids in data/sources.csv.
--split test passes `authorize_split` first (path outside the repository, then a typed
confirmation in an interactive terminal), the same gate every eval tool uses.

Errors fail validation (exit code 1); warnings are reported only.
"""

import argparse
import hashlib
import json
import os
import sys
import textwrap
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.config import PROJECT_ROOT, Settings
from ingestion.sources import SchemeId, SourcesError

EVAL_DIR = Path(__file__).resolve().parent
DEV_PATH = EVAL_DIR / "dev.jsonl"
SCHEMA_PATH = EVAL_DIR / "schema.json"

Split = Literal["dev", "test"]
ID_PREFIX: dict[str, str] = {"dev": "d", "test": "t"}

Language = Literal["en", "hi", "hi-Latn", "hinglish"]
Script = Literal["Latn", "Deva"]
SCRIPT_FOR_LANGUAGE: dict[str, str] = {
    "en": "Latn",
    "hi": "Deva",
    "hi-Latn": "Latn",
    "hinglish": "Latn",
}
Behaviour = Literal[
    "answer",
    "answer_with_staleness",
    "answer_limited",
    "correct_premise",
    "follow_up",
    "per_scheme",
    "abstain",
]
# Built from the values used in eval/dev.jsonl. A new category must be added here first.
Category = Literal[
    "ambiguous_scope",
    "comparison",
    "cross_chunk_dependency",
    "distractor",
    "expired_rule",
    "inference",
    "limited_coverage",
    "list",
    "missing_attributes",
    "multi_scheme",
    "multi_section",
    "nuance",
    "out_of_scope",
    "outdated",
    "single_fact",
    "table",
    "time_sensitive",
    "typos",
    "unanswerable",
    "week1_failure",
    "week1_manual",
    "wrong_premise",
]
Status = Literal["ready", "draft"]
GoldMode = Literal["any", "all"]

# SCORING.md §1a: behaviours for which the field must be non-empty.
FACTS_REQUIRED = frozenset(
    {
        "answer",
        "answer_with_staleness",
        "answer_limited",
        "correct_premise",
        "per_scheme",
        "follow_up",
    }
)
SOURCE_DOCS_REQUIRED = frozenset(
    {"answer", "answer_with_staleness", "answer_limited", "correct_premise", "per_scheme"}
)
# SCORING.md §3: no gold evidence by design (gold_chunk_ids must be empty).
NO_GOLD = frozenset({"abstain", "follow_up"})
# SCORING.md §1a: answerable = gold labels expected once labelled.
ANSWERABLE = frozenset(get_args(Behaviour)) - NO_GOLD
LIST_FIELDS = (
    "expected_schemes",
    "categories",
    "expected_key_facts",
    "must_not_contain",
    "expected_source_docs",
    "gold_chunk_ids",
)


class EvalQuestion(BaseModel):
    """One evaluation record: one line of eval/dev.jsonl or of the test file."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        json_schema_extra={"$schema": "https://json-schema.org/draft/2020-12/schema"},
    )

    id: str = Field(pattern=r"^[dt][0-9]{3}$", description="d### (dev) or t### (test)")
    question: str = Field(min_length=1)
    language: Language
    script: Script = Field(description="hi -> Deva; en, hi-Latn, hinglish -> Latn")
    expected_schemes: list[SchemeId]
    categories: list[Category]
    expected_behaviour: Behaviour
    expected_key_facts: list[str]
    must_not_contain: list[str]
    expected_source_docs: list[str]
    gold_chunk_ids: list[str]
    needs_verification: bool
    notes: str
    status: Status
    gold_mode: GoldMode | None = Field(
        description="any | all | null (no gold by design, or not labelled yet); no default"
    )


def schema_json() -> str:
    """eval/schema.json content, generated from `EvalQuestion`."""
    return json.dumps(EvalQuestion.model_json_schema(), indent=2, ensure_ascii=False) + "\n"


# ---------------------------------------------------------------- issues and report


@dataclass(frozen=True)
class Issue:
    level: Literal["error", "warning"]
    where: str  # record id and line, e.g. "d047 (line 45)"; "dataset" for whole-file checks
    field: str
    rule: str
    message: str
    line: int | None = None  # None: dataset-level (listed after per-line issues)

    def __str__(self) -> str:
        return f"{self.where} | {self.field} | {self.rule}: {self.message}"


@dataclass
class Report:
    split: str
    sha256: str
    lines: int = 0
    records: list[EvalQuestion] = field(default_factory=list)  # records that parsed
    issues: list[Issue] = field(default_factory=list)
    gold_check: str = ""
    source_check: str = ""

    def _sorted(self, level: str) -> list[Issue]:
        found = [i for i in self.issues if i.level == level]
        return sorted(found, key=lambda i: (i.line is None, i.line or 0))

    @property
    def errors(self) -> list[Issue]:
        return self._sorted("error")

    @property
    def warnings(self) -> list[Issue]:
        return self._sorted("warning")


class GoldIndexError(RuntimeError):
    """The current chunk files needed to check gold chunk_ids are missing."""


# Returns (known chunk_ids, description of where they came from). Called only when at
# least one record has gold chunk_ids.
ChunkIds = Callable[[], tuple[set[str], str]]
# Returns the doc_ids in data/sources.csv (raises SourcesError). Called only when at least
# one record lists expected_source_docs.
DocIds = Callable[[], set[str]]


def source_doc_ids(settings: Settings) -> set[str]:
    """Every doc_id in data/sources.csv, whatever its status."""
    from ingestion.sources import load_sources

    return {r.doc_id for r in load_sources(settings.sources_csv)}


def current_chunks(settings: Settings) -> tuple[dict[str, dict], str]:
    """chunk_id -> chunk record (as written in the reviewed chunk file) for the current
    version of every document in the manifest, plus a description of the source."""
    from ingestion.chunk import CHUNKER_VERSION
    from ingestion.embed_index import chunks_path
    from ingestion.manifest import current_row, load_manifest

    rows = load_manifest(settings.manifest_csv)
    if not rows:
        raise GoldIndexError(f"{settings.manifest_csv} lists no documents")
    chunks: dict[str, dict] = {}
    docs = sorted({r.doc_id for r in rows})
    for doc_id in docs:
        row = current_row(rows, doc_id)
        path = chunks_path(settings.processed_dir / doc_id / f"v{row.version}")
        if not path.exists():
            raise GoldIndexError(f"{doc_id} v{row.version}: {path} not found")
        chunks |= {c["chunk_id"]: c for c in json.loads(path.read_text(encoding="utf-8"))}
    return (
        chunks,
        f"{len(chunks)} current chunks in {len(docs)} documents (chunker_version {CHUNKER_VERSION})",
    )


def current_chunk_ids(settings: Settings) -> tuple[set[str], str]:
    """chunk_ids of the current version of every document in the manifest."""
    chunks, source = current_chunks(settings)
    return set(chunks), source


# ---------------------------------------------------------------- validation


def _error(where: str, field_: str, rule: str, message: str, line: int | None) -> Issue:
    return Issue("error", where, field_, rule, message, line)


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    keys = [k for k, _ in pairs]
    duplicates = sorted({k for k in keys if keys.count(k) > 1})
    if duplicates:
        raise ValueError(f"duplicate key(s): {', '.join(duplicates)}")
    return dict(pairs)


def _lines(text: str) -> list[str]:
    # split("\n"), not splitlines(): JSON strings may contain U+2028 and other separators.
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()  # final newline
    return [line.removesuffix("\r") for line in lines]


def _short(value: object) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= 60 else text[:59] + "…"


def _schema_issue(where: str, line: int, err: dict) -> Issue:
    loc = ".".join(str(p) for p in err["loc"]) or "-"
    message = (
        err["msg"] if err["type"] == "missing" else f"{err['msg']} (got {_short(err['input'])})"
    )
    return _error(where, loc, err["type"], message, line)


def _norm_text(text: str) -> str:
    return " ".join(text.split()).casefold()


def _record_issues(r: EvalQuestion, where: str, line: int, split: str) -> list[Issue]:
    out: list[Issue] = []
    prefix = ID_PREFIX[split]
    if not r.id.startswith(prefix):
        out.append(_error(where, "id", "id_prefix", f"{split} ids start with '{prefix}'", line))
    if not r.question.strip():
        out.append(_error(where, "question", "question_blank", "question is only whitespace", line))
    script = SCRIPT_FOR_LANGUAGE[r.language]
    if r.script != script:
        out.append(
            _error(
                where,
                "script",
                "script_language",
                f"language {r.language} needs script {script}, got {r.script}",
                line,
            )
        )
    if r.needs_verification and r.status == "ready":
        out.append(
            _error(
                where,
                "status",
                "verification_status",
                "needs_verification is true, so status must be draft",
                line,
            )
        )
    if not r.needs_verification and r.status == "draft":
        out.append(
            Issue(
                "warning",
                where,
                "needs_verification",
                "verification_status",
                "status is draft but needs_verification is false",
                line,
            )
        )
    for name in LIST_FIELDS:
        seen: dict[str, int] = {}
        for i, item in enumerate(getattr(r, name)):
            if not item.strip():
                out.append(_error(where, f"{name}.{i}", "empty_item", "empty string in list", line))
                continue
            key = _norm_text(item)
            if key in seen:
                out.append(
                    _error(
                        where,
                        f"{name}.{i}",
                        "duplicate_item",
                        f"same as item {seen[key]} (ignoring case and repeated spaces)",
                        line,
                    )
                )
            else:
                seen[key] = i
    if r.expected_behaviour in NO_GOLD and r.gold_chunk_ids:
        out.append(
            _error(
                where,
                "gold_chunk_ids",
                "gold_not_allowed",
                f"must be empty for {r.expected_behaviour} (with gold_mode null)",
                line,
            )
        )
    elif r.gold_chunk_ids and r.gold_mode is None:
        out.append(
            _error(
                where,
                "gold_mode",
                "gold_mode",
                "gold_chunk_ids is non-empty, so gold_mode must be any or all",
                line,
            )
        )
    if not r.gold_chunk_ids and r.gold_mode is not None:
        out.append(
            _error(
                where,
                "gold_mode",
                "gold_mode",
                f"gold_mode is {r.gold_mode} but gold_chunk_ids is empty (use null)",
                line,
            )
        )
    # SCORING.md §1a: error for a ready record, warning for a draft.
    level = "error" if r.status == "ready" else "warning"
    suffix = "" if level == "error" else " (draft record: warning only)"
    out_of_scope_abstain = r.expected_behaviour == "abstain" and "out_of_scope" in r.categories
    required = [
        ("expected_key_facts", r.expected_behaviour in FACTS_REQUIRED, r.expected_behaviour),
        (
            "expected_source_docs",
            r.expected_behaviour in SOURCE_DOCS_REQUIRED,
            r.expected_behaviour,
        ),
        (
            "expected_schemes",
            not out_of_scope_abstain,
            "every record except an out-of-scope abstain (abstain + category out_of_scope)",
        ),
    ]
    for name, needed, scope in required:
        if needed and not getattr(r, name):
            out.append(
                Issue(
                    level,
                    where,
                    name,
                    "required_non_empty",
                    f"must be non-empty for {scope}{suffix}",
                    line,
                )
            )
    return out


def _duplicate_issues(raw: list[tuple[int, str, dict]]) -> list[Issue]:
    out: list[Issue] = []
    ids: dict[str, int] = {}
    questions: dict[str, str] = {}
    for line, where, obj in raw:
        rid, question = obj.get("id"), obj.get("question")
        if isinstance(rid, str):
            if rid in ids:
                out.append(
                    _error(where, "id", "duplicate_id", f"id also used on line {ids[rid]}", line)
                )
            else:
                ids[rid] = line
        if isinstance(question, str) and question.strip():
            key = _norm_text(question)
            if key in questions:
                out.append(
                    _error(
                        where,
                        "question",
                        "duplicate_question",
                        f"same question as {questions[key]} (ignoring case and repeated spaces)",
                        line,
                    )
                )
            else:
                questions[key] = where
    return out


def _gold_issues(
    parsed: list[tuple[int, str, EvalQuestion]], chunk_ids: ChunkIds
) -> tuple[list[Issue], str]:
    # Gold on abstain/follow_up is already an error (gold_not_allowed): not looked up.
    labelled = [
        (line, where, r)
        for line, where, r in parsed
        if r.gold_chunk_ids and r.expected_behaviour not in NO_GOLD
    ]
    if not labelled:
        return [], "no gold chunk_ids to check"
    try:
        known, source = chunk_ids()
    except GoldIndexError as exc:
        issues = [
            _error(where, "gold_chunk_ids", "gold_index", f"cannot check gold ids: {exc}", line)
            for line, where, _ in labelled
        ]
        return issues, f"not possible: {exc}"
    issues = [
        _error(
            where,
            f"gold_chunk_ids.{i}",
            "gold_unknown",
            f"{chunk_id} is not in the current chunk files",
            line,
        )
        for line, where, r in labelled
        for i, chunk_id in enumerate(r.gold_chunk_ids)
        if chunk_id.strip() and chunk_id not in known  # empty items: already empty_item
    ]
    total = sum(len(r.gold_chunk_ids) for _, _, r in labelled)
    return issues, f"{total} gold chunk_id(s) checked against {source}"


def _source_doc_issues(
    parsed: list[tuple[int, str, EvalQuestion]], doc_ids: DocIds
) -> tuple[list[Issue], str]:
    listed = [(line, where, r) for line, where, r in parsed if r.expected_source_docs]
    if not listed:
        return [], "no expected_source_docs to check"
    try:
        known = doc_ids()
    except SourcesError as exc:
        issue = Issue(
            "error",
            "dataset",
            "expected_source_docs",
            "sources_unavailable",
            f"cannot check expected_source_docs: {exc}",
        )
        return [issue], f"not possible: {exc}"
    issues = [
        _error(
            where,
            f"expected_source_docs.{i}",
            "unknown_source_doc",
            f"{doc_id} is not a doc_id in data/sources.csv",
            line,
        )
        for line, where, r in listed
        for i, doc_id in enumerate(r.expected_source_docs)
        if doc_id.strip() and doc_id not in known  # empty items: already empty_item
    ]
    total = sum(len(r.expected_source_docs) for _, _, r in listed)
    return issues, f"{total} expected_source_docs checked against {len(known)} doc_ids"


def _summary_warnings(records: list[EvalQuestion]) -> list[Issue]:
    out: list[Issue] = []
    drafts = [r.id for r in records if r.status == "draft"]
    if drafts:
        out.append(
            Issue(
                "warning",
                "dataset",
                "status",
                "draft",
                f"{len(drafts)} draft record(s), excluded from headline metrics: {', '.join(drafts)}",
            )
        )
    unlabelled = [r for r in records if r.expected_behaviour in ANSWERABLE and not r.gold_chunk_ids]
    if unlabelled:
        ready = sum(1 for r in unlabelled if r.status == "ready")
        out.append(
            Issue(
                "warning",
                "dataset",
                "gold_chunk_ids",
                "unlabelled",
                f"{len(unlabelled)} answerable record(s) not gold-labelled yet (ready {ready}, "
                f"draft {len(unlabelled) - ready}), excluded from retrieval metrics: "
                + ", ".join(r.id for r in unlabelled),
            )
        )
    return out


def validate_bytes(data: bytes, split: Split, chunk_ids: ChunkIds, doc_ids: DocIds) -> Report:
    """Validate the raw bytes of an eval file. Never modifies anything."""
    report = Report(split=split, sha256=hashlib.sha256(data).hexdigest())
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        report.issues.append(
            _error("file", "-", "encoding", f"not valid UTF-8 (byte {exc.start}: {exc.reason})", 0)
        )
        return report
    lines = _lines(text)
    report.lines = len(lines)
    raw: list[tuple[int, str, dict]] = []
    parsed: list[tuple[int, str, EvalQuestion]] = []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            report.issues.append(_error(f"line {n}", "-", "json", "empty line", n))
            continue
        try:
            obj = json.loads(line, object_pairs_hook=_no_duplicate_keys)
        except ValueError as exc:
            report.issues.append(_error(f"line {n}", "-", "json", f"invalid JSON: {exc}", n))
            continue
        if not isinstance(obj, dict):
            report.issues.append(_error(f"line {n}", "-", "json", "line is not a JSON object", n))
            continue
        where = f"{obj['id']} (line {n})" if isinstance(obj.get("id"), str) else f"line {n}"
        raw.append((n, where, obj))
        try:
            parsed.append((n, where, EvalQuestion.model_validate(obj)))
        except ValidationError as exc:
            report.issues += [_schema_issue(where, n, err) for err in exc.errors()]

    report.issues += _duplicate_issues(raw)
    for n, where, record in parsed:
        report.issues += _record_issues(record, where, n, split)
    gold, report.gold_check = _gold_issues(parsed, chunk_ids)
    docs, report.source_check = _source_doc_issues(parsed, doc_ids)
    report.issues += gold + docs
    report.records = [r for _, _, r in parsed]
    report.issues += _summary_warnings(report.records)
    return report


def validate_file(path: Path, split: Split, chunk_ids: ChunkIds, doc_ids: DocIds) -> Report:
    """Read `path` once (read-only) and validate it."""
    return validate_bytes(path.read_bytes(), split, chunk_ids, doc_ids)


def inside_repository(path: Path) -> bool:
    """True if `path`, resolved canonically (relative parts, `..`, symlinks and junctions
    resolved; case-insensitive where the OS is), lies inside the repository."""
    target = os.path.normcase(os.path.realpath(path))
    root = os.path.normcase(os.path.realpath(PROJECT_ROOT))
    try:
        return os.path.commonpath([target, root]) == root
    except ValueError:  # different drives on Windows
        return False


def eval_path(split: Split, file: Path | None) -> Path:
    """File to read. The test set has no default location: it lives outside the repo.
    Checks the path only; nothing is opened."""
    if split == "dev":
        return file or DEV_PATH
    if file is None:
        raise ValueError("the test set is kept outside the repository: pass --file <path>")
    if inside_repository(file):
        raise ValueError(f"{file} is inside the repository; the test set is kept outside it")
    return Path(os.path.realpath(file))


class ConfirmationRefused(RuntimeError):
    """The typed confirmation for the held-out test split was not given."""


def stdin_is_terminal(stream: object | None = None) -> bool:
    """True only for an interactive terminal. On Windows `isatty()` is also true for the
    NUL device, so a real console is required as well (GetConsoleMode succeeds)."""
    stream = sys.stdin if stream is None else stream
    isatty = getattr(stream, "isatty", None)
    if not (callable(isatty) and isatty()):
        return False
    if sys.platform != "win32":
        return True
    import ctypes
    import msvcrt

    try:
        handle = msvcrt.get_osfhandle(stream.fileno())
    except (AttributeError, OSError, ValueError):
        return False
    mode = ctypes.c_uint32()
    return bool(ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)))


def confirm_test_split(
    ask: Callable[[str], str] | None = None, is_terminal: Callable[[], bool] | None = None
) -> None:
    """Typed confirmation, required before any tool reads the test set.

    Refuses unless stdin is an interactive terminal, so no script or agent can run the
    test split unattended. Raises ConfirmationRefused unless the answer is exactly "test"
    (surrounding spaces ignored); end of input or Ctrl-C also refuses.
    """
    ask = ask or input  # looked up at call time
    is_terminal = is_terminal or stdin_is_terminal
    if not is_terminal():
        raise ConfirmationRefused(
            "--split test needs an interactive terminal to confirm; refusing to continue"
        )
    try:
        answer = ask('This uses the held-out TEST set. Type "test" to continue: ')
    except (EOFError, KeyboardInterrupt):
        answer = ""
    if answer.strip() != "test":
        raise ConfirmationRefused("test split not confirmed; nothing was read")


def authorize_split(split: Split, file: Path | None) -> Path:
    """The one gate every tool passes before touching an eval split. Reads nothing.

    1. Resolve the supplied path (ValueError if the test split has no --file, or if the
       canonical path lies inside the repository).
    2. Test split only: require a real interactive terminal and the typed word "test"
       (ConfirmationRefused otherwise; EOF and Ctrl-C refuse too).
    Only after this returns may a tool read the test file or load test-related data.
    """
    path = eval_path(split, file)
    if split == "test":
        confirm_test_split()
    return path


# ---------------------------------------------------------------- coverage


def _tally(
    records: Iterable[EvalQuestion],
    key: Callable[[EvalQuestion], list[str]],
    values: Iterable[str] = (),
) -> dict[str, list[int]]:
    """value -> [total, ready, draft]; `values` are listed even when their count is 0."""
    out: dict[str, list[int]] = {v: [0, 0, 0] for v in values}
    for r in records:
        for v in key(r):
            row = out.setdefault(v, [0, 0, 0])
            row[0] += 1
            row[1 if r.status == "ready" else 2] += 1
    return out


def coverage(records: list[EvalQuestion]) -> dict[str, dict[str, list[int]]]:
    """Counts per section and value, each as [total, ready, draft]."""
    answerable = [r for r in records if r.expected_behaviour in ANSWERABLE]
    schemes = _tally(records, lambda r: r.expected_schemes or ["(none)"])
    return {
        "records": _tally(records, lambda r: ["all"], ["all"]),
        "language": _tally(records, lambda r: [r.language], get_args(Language)),
        "behaviour": _tally(records, lambda r: [r.expected_behaviour], get_args(Behaviour)),
        "scheme": dict(sorted(schemes.items())),
        "category": _tally(records, lambda r: r.categories or ["(none)"], get_args(Category)),
        "gold_mode": _tally(records, lambda r: [r.gold_mode or "null"], ["any", "all", "null"]),
        "answerable_gold": _tally(
            answerable,
            lambda r: ["labelled" if r.gold_chunk_ids else "unlabelled"],
            ["labelled", "unlabelled"],
        ),
    }


def render(report: Report, path: Path) -> str:
    shown = path.resolve()
    shown = shown.relative_to(PROJECT_ROOT) if shown.is_relative_to(PROJECT_ROOT) else shown
    errors, warnings = report.errors, report.warnings
    out = [
        f"Eval dataset validation: {shown.as_posix()} (split {report.split})",
        f"SHA-256: {report.sha256}",
        f"Lines: {report.lines} | records parsed: {len(report.records)}",
        f"Gold check: {report.gold_check or '-'}",
        f"Source-doc check: {report.source_check or '-'}",
        "",
        f"Errors: {len(errors)}",
    ]
    wrap = {"width": 100, "subsequent_indent": " " * 6}
    out += [textwrap.fill(f"  - {i}", **wrap) for i in errors]
    out += ["", f"Warnings: {len(warnings)}"]
    out += [textwrap.fill(f"  - {i}", **wrap) for i in warnings]

    cov = coverage(report.records)
    total, ready, draft = cov["records"]["all"]
    out += ["", "Coverage (total / ready / draft)", f"  records: {total} / {ready} / {draft}"]
    for section in ("language", "behaviour", "scheme", "category", "gold_mode"):
        out.append(f"  {section}:")
        out += [f"    {v:<24}{t:>4} {r:>4} {d:>4}" for v, (t, r, d) in cov[section].items()]
    labelled, unlabelled = cov["answerable_gold"]["labelled"], cov["answerable_gold"]["unlabelled"]
    answerable = labelled[0] + unlabelled[0]
    share = f"{labelled[0] / answerable:.0%}" if answerable else "n/a"
    out += [
        f"  gold labels: {labelled[0]} of {answerable} answerable records labelled ({share}); "
        f"unlabelled {unlabelled[0]} (ready {unlabelled[1]}, draft {unlabelled[2]})",
        "",
        f"Result: {'FAIL' if errors else 'PASS'} ({len(errors)} errors, {len(warnings)} warnings)",
    ]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # redirected stdout on Windows defaults to cp1252
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument(
        "--file", type=Path, help="file to validate (default eval/dev.jsonl; required for test)"
    )
    parser.add_argument(
        "--write-schema", action="store_true", help="regenerate eval/schema.json and exit"
    )
    args = parser.parse_args(argv)
    if args.write_schema:
        SCHEMA_PATH.write_text(schema_json(), encoding="utf-8", newline="\n")
        print(f"Wrote {SCHEMA_PATH.relative_to(PROJECT_ROOT).as_posix()}")
        return 0
    try:
        path = authorize_split(args.split, args.file)  # test: path checks, then confirmation
    except ValueError as exc:
        parser.error(str(exc))
    except ConfirmationRefused as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 2
    if not path.is_file():
        parser.error(f"{path} not found")

    from app.config import get_settings

    def chunk_ids() -> tuple[set[str], str]:
        return current_chunk_ids(get_settings())

    def doc_ids() -> set[str]:
        return source_doc_ids(get_settings())

    report = validate_file(path, args.split, chunk_ids, doc_ids)
    print(render(report, path))
    return 1 if report.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
