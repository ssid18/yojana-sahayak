"""Eval dataset model, schema and validator. Fictional records only; never the real eval files."""

import csv
import hashlib
import json
from pathlib import Path
from typing import get_args

import pytest

from app.config import PROJECT_ROOT
from eval.dataset import (
    ANSWERABLE,
    DEV_PATH,
    FACTS_REQUIRED,
    LIST_FIELDS,
    SCHEMA_PATH,
    SOURCE_DOCS_REQUIRED,
    EvalQuestion,
    GoldIndexError,
    Report,
    coverage,
    current_chunk_ids,
    eval_path,
    main,
    schema_json,
    source_doc_ids,
    validate_bytes,
    validate_file,
)
from ingestion.sources import COLUMNS as SOURCE_COLUMNS
from ingestion.sources import SchemeId, SourcesError

A, B = "aaaaaaaaaaaaaaaa", "bbbbbbbbbbbbbbbb"
KNOWN = {A, B}
DOCS = {"doc_urban", "doc_gramin", "doc_kisan"}  # fictional doc_ids standing in for sources.csv


def rec(n: int = 1, **overrides) -> dict:  # noqa: ANN003
    """A valid, labelled, ready `answer` record about a fictional scheme."""
    record = {
        "id": f"d{n:03d}",
        "question": f"What does rule {n} of Test Scheme Alpha say?",
        "language": "en",
        "script": "Latn",
        "expected_schemes": ["pmay_u"],
        "categories": ["single_fact"],
        "expected_behaviour": "answer",
        "expected_key_facts": ["Members get a blue card"],
        "must_not_contain": [],
        "expected_source_docs": ["doc_urban"],
        "gold_chunk_ids": [A],
        "needs_verification": False,
        "notes": "",
        "status": "ready",
        "gold_mode": "any",
    }
    return record | overrides


def abstain(n: int, **overrides) -> dict:  # noqa: ANN003
    no_gold = {"gold_chunk_ids": [], "gold_mode": None}
    return (
        rec(
            n,
            expected_behaviour="abstain",
            categories=["unanswerable"],
            expected_key_facts=[],
            expected_source_docs=[],
            **no_gold,
        )
        | overrides
    )


def follow_up(n: int, **overrides) -> dict:  # noqa: ANN003
    return (
        rec(
            n,
            expected_behaviour="follow_up",
            categories=["missing_attributes"],
            expected_key_facts=["Asks which card the member holds"],
            expected_source_docs=[],
            gold_chunk_ids=[],
            gold_mode=None,
        )
        | overrides
    )


def to_bytes(*records: dict | str) -> bytes:
    lines = [r if isinstance(r, str) else json.dumps(r, ensure_ascii=False) for r in records]
    return ("\n".join(lines) + "\n").encode("utf-8")


def known_chunks() -> tuple[set[str], str]:
    return set(KNOWN), "fake chunks"


def known_docs() -> set[str]:
    return set(DOCS)


def validate(*records: dict | str, split: str = "dev") -> Report:
    return validate_bytes(to_bytes(*records), split, known_chunks, known_docs)


def rules(report: Report, level: str = "error") -> list[tuple[str, str]]:
    issues = report.errors if level == "error" else report.warnings
    return [(i.field, i.rule) for i in issues]


def never_called() -> tuple[set[str], str]:
    raise AssertionError("chunk files must not be read when no record has gold ids")


def never_docs() -> set[str]:
    raise AssertionError("sources.csv must not be read when no record lists source docs")


# ---------------------------------------------------------------- valid records


def test_valid_records_have_no_issues_and_allowed_empty_arrays_pass() -> None:
    out_of_scope = abstain(3, categories=["out_of_scope"], expected_schemes=[])
    labelled_all = rec(5, gold_chunk_ids=[A, B], gold_mode="all")
    r = validate(rec(1), abstain(2), out_of_scope, follow_up(4), labelled_all)
    assert r.issues == []
    assert [x.id for x in r.records] == ["d001", "d002", "d003", "d004", "d005"]
    assert r.gold_check == "3 gold chunk_id(s) checked against fake chunks"
    assert r.source_check == "2 expected_source_docs checked against 3 doc_ids"


def test_records_are_kept_exactly_as_written() -> None:
    odd = rec(1, question="  What does   Test Scheme Alpha say?  ", notes="Kept as is ₹ ✓")
    r = validate(odd)
    assert [x.model_dump() for x in r.records] == [odd]


# ---------------------------------------------------------------- structure


def test_missing_extra_and_wrong_type_fields_are_errors() -> None:
    missing = rec(1)
    del missing["notes"]
    r = validate(
        missing,
        rec(2, extra_field=1),
        rec(3, needs_verification="false"),
        rec(4, gold_chunk_ids=A),
        rec(5, notes=None),
        rec(6, question=""),
        rec(7, expected_key_facts=[1]),
    )
    assert rules(r) == [
        ("notes", "missing"),
        ("extra_field", "extra_forbidden"),
        ("needs_verification", "bool_type"),
        ("gold_chunk_ids", "list_type"),
        ("notes", "string_type"),
        ("question", "string_too_short"),
        ("expected_key_facts.0", "string_type"),
    ]
    assert r.records == []
    assert r.errors[0].where == "d001 (line 1)"


def test_gold_mode_is_required_and_never_defaults() -> None:
    assert EvalQuestion.model_fields["gold_mode"].is_required()
    record = rec(1)
    del record["gold_mode"]
    assert rules(validate(record)) == [("gold_mode", "missing")]


def test_malformed_lines_are_errors_and_other_lines_are_still_validated() -> None:
    r = validate("{not json", "", '{"id": "d003", "id": "d004"}', "[1, 2]", rec(5))
    assert [(i.line, i.rule) for i in r.errors] == [
        (1, "json"),
        (2, "json"),
        (3, "json"),
        (4, "json"),
    ]
    assert "empty line" in r.errors[1].message
    assert "duplicate key(s): id" in r.errors[2].message
    assert [x.id for x in r.records] == ["d005"]
    assert r.lines == 5


def test_invalid_utf8_is_one_error() -> None:
    r = validate_bytes(b'{"id": "d001"}\n\xff\n', "dev", never_called, never_docs)
    assert [i.rule for i in r.errors] == ["encoding"] and r.records == []


@pytest.mark.parametrize(
    ("override", "field"),
    [
        ({"language": "hi-Deva"}, "language"),
        ({"script": "Cyrl"}, "script"),
        ({"expected_behaviour": "answer_only"}, "expected_behaviour"),
        ({"categories": ["single_fact", "made_up"]}, "categories.1"),
        ({"status": "final"}, "status"),
        ({"gold_mode": "some"}, "gold_mode"),
    ],
)
def test_invalid_enum_values_are_errors(override: dict, field: str) -> None:
    assert rules(validate(rec(1, **override))) == [(field, "literal_error")]


# ---------------------------------------------------------------- ids and duplicates


def test_duplicate_ids_and_questions_are_errors() -> None:
    first = rec(1)
    same_question = rec(3, question="  WHAT does rule 1 of  Test Scheme Alpha say?")
    r = validate(first, rec(1, question="Another question?"), same_question)
    assert [(i.line, i.field, i.rule) for i in r.errors] == [
        (2, "id", "duplicate_id"),
        (3, "question", "duplicate_question"),
    ]
    assert "line 1" in r.errors[0].message and "d001 (line 1)" in r.errors[1].message


def test_id_prefix_must_match_the_split() -> None:
    assert rules(validate(rec(1, id="t001"))) == [("id", "id_prefix")]
    assert rules(validate(rec(1), split="test")) == [("id", "id_prefix")]
    assert validate(rec(1, id="t001"), split="test").errors == []
    for bad in ("x001", "d01", "d0001", "d१२३"):
        assert rules(validate(rec(1, id=bad))) == [("id", "string_pattern_mismatch")]


def test_gaps_in_ids_are_allowed() -> None:
    assert validate(rec(1), rec(30), rec(99)).errors == []


# ---------------------------------------------------------------- record rules


@pytest.mark.parametrize(
    ("language", "script", "ok"),
    [
        ("en", "Latn", True),
        ("hi", "Deva", True),
        ("hi-Latn", "Latn", True),
        ("hinglish", "Latn", True),
        ("hi", "Latn", False),
        ("en", "Deva", False),
        ("hi-Latn", "Deva", False),
        ("hinglish", "Deva", False),
    ],
)
def test_script_must_match_language(language: str, script: str, ok: bool) -> None:
    r = validate(rec(1, language=language, script=script))
    assert rules(r) == ([] if ok else [("script", "script_language")])


def test_needs_verification_requires_draft_status() -> None:
    assert rules(validate(rec(1, needs_verification=True))) == [("status", "verification_status")]
    assert validate(rec(1, needs_verification=True, status="draft")).errors == []


def test_gold_mode_must_match_gold_ids() -> None:
    assert rules(validate(rec(1, gold_mode=None))) == [("gold_mode", "gold_mode")]
    for mode in ("any", "all"):
        assert rules(validate(rec(1, gold_chunk_ids=[], gold_mode=mode))) == [
            ("gold_mode", "gold_mode")
        ]
    assert validate(rec(1, gold_chunk_ids=[], gold_mode=None)).errors == []


def test_gold_ids_must_exist_in_the_current_chunk_files() -> None:
    r = validate(rec(1, gold_chunk_ids=[A, "cccccccccccccccc"]))
    assert rules(r) == [("gold_chunk_ids.1", "gold_unknown")]
    assert "cccccccccccccccc" in r.errors[0].message


def test_chunk_files_are_read_only_when_a_record_has_gold_ids() -> None:
    r = validate_bytes(to_bytes(abstain(1), follow_up(2)), "dev", never_called, never_docs)
    assert r.issues == [] and r.gold_check == "no gold chunk_ids to check"

    def missing() -> tuple[set[str], str]:
        raise GoldIndexError("doc_urban v1: chunks file not found")

    r = validate_bytes(to_bytes(rec(1)), "dev", missing, known_docs)
    assert rules(r) == [("gold_chunk_ids", "gold_index")]
    assert r.gold_check.startswith("not possible")


@pytest.mark.parametrize("gold_mode", [None, "any", "all"])
def test_gold_ids_are_not_allowed_on_abstain_or_follow_up(gold_mode: str | None) -> None:
    for record in (abstain(1), follow_up(1)):
        record |= {"gold_chunk_ids": [A], "gold_mode": gold_mode}
        r = validate_bytes(to_bytes(record), "dev", never_called, never_docs)
        assert rules(r) == [("gold_chunk_ids", "gold_not_allowed")]
        assert r.records[0].gold_chunk_ids == [A]  # reported, never removed


def test_draft_without_needs_verification_is_a_warning() -> None:
    r = validate(rec(1, status="draft"))
    assert r.errors == []
    assert ("needs_verification", "verification_status") in rules(r, "warning")
    assert ("needs_verification", "verification_status") not in rules(validate(rec(1)), "warning")


def test_expected_schemes_must_be_known_scheme_ids() -> None:
    assert set(get_args(SchemeId)) == {"pm_kisan", "pmay_g", "pmay_u", "pm_jay"}
    every = rec(1, expected_schemes=["pm_kisan", "pmay_g", "pmay_u", "pm_jay"])
    assert validate(every).errors == []
    unknown = rec(1, expected_schemes=["pmay_u", "atal_pension"])
    assert rules(validate(unknown)) == [("expected_schemes.1", "literal_error")]


def test_expected_source_docs_must_be_doc_ids_in_sources_csv() -> None:
    r = validate(rec(1, expected_source_docs=["doc_urban", "doc_missing"]))
    assert rules(r) == [("expected_source_docs.1", "unknown_source_doc")]
    assert "doc_missing" in r.errors[0].message


def test_sources_csv_is_read_only_when_a_record_lists_source_docs() -> None:
    r = validate_bytes(to_bytes(abstain(1), follow_up(2)), "dev", never_called, never_docs)
    assert r.issues == [] and r.source_check == "no expected_source_docs to check"

    def broken() -> set[str]:
        raise SourcesError("data/sources.csv not found")

    r = validate_bytes(to_bytes(rec(1), rec(2)), "dev", known_chunks, broken)
    assert [(i.where, i.field, i.rule) for i in r.errors] == [
        ("dataset", "expected_source_docs", "sources_unavailable")
    ]


def test_source_doc_ids_reads_every_doc_id_in_sources_csv(settings) -> None:  # noqa: ANN001
    with pytest.raises(SourcesError, match="not found"):
        source_doc_ids(settings)
    settings.sources_csv.parent.mkdir(parents=True)
    with settings.sources_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SOURCE_COLUMNS)
        writer.writeheader()
        for doc_id, status in (("doc_urban", "approved"), ("doc_held", "hold")):
            writer.writerow(
                {
                    "doc_id": doc_id,
                    "scheme_id": "pmay_u",
                    "document_title": "Test document",
                    "source_url": f"https://example.gov.in/{doc_id}.pdf",
                    "doc_type": "guideline",
                    "expect_tables": "false",
                    "ocr": "false",
                    "status": status,
                    "notes": "",
                    "staleness_notice": "",
                }
            )
    assert source_doc_ids(settings) == {"doc_urban", "doc_held"}


@pytest.mark.parametrize(
    ("name", "rule"),
    [
        ("expected_schemes", "literal_error"),  # typed lists reject "" as an unknown value
        ("categories", "literal_error"),
        ("expected_key_facts", "empty_item"),
        ("must_not_contain", "empty_item"),
        ("expected_source_docs", "empty_item"),
        ("gold_chunk_ids", "empty_item"),
    ],
)
@pytest.mark.parametrize("blank", ["", "   "])
def test_empty_strings_in_lists_are_errors(name: str, rule: str, blank: str) -> None:
    assert name in LIST_FIELDS
    items = rec(1)[name] + [blank]
    r = validate(rec(1, **{name: items}))
    assert rules(r) == [(f"{name}.{len(items) - 1}", rule)]


@pytest.mark.parametrize(
    ("name", "items"),
    [
        ("expected_schemes", ["pmay_u", "pmay_u"]),
        ("categories", ["list", "list"]),
        ("expected_key_facts", ["Members get a blue card", "members get a  BLUE card"]),
        ("must_not_contain", ["red car", "red car"]),
        ("expected_source_docs", ["doc_urban", "doc_urban"]),
        ("gold_chunk_ids", [A, A]),
    ],
)
def test_duplicate_items_in_lists_are_errors(name: str, items: list[str]) -> None:
    assert sorted(LIST_FIELDS) == sorted(
        [
            "expected_schemes",
            "categories",
            "expected_key_facts",
            "must_not_contain",
            "expected_source_docs",
            "gold_chunk_ids",
        ]
    )
    r = validate(rec(1, **{name: items}))
    assert rules(r) == [(f"{name}.1", "duplicate_item")]
    assert "same as item 0" in r.errors[0].message
    assert r.records[0].model_dump()[name] == items  # reported, never de-duplicated


@pytest.mark.parametrize("behaviour", sorted(FACTS_REQUIRED))
def test_key_facts_rule_is_an_error_when_ready_and_a_warning_when_draft(behaviour: str) -> None:
    extra = {"expected_source_docs": [], "gold_chunk_ids": [], "gold_mode": None}
    base = {"expected_behaviour": behaviour, "expected_key_facts": []}
    if behaviour == "follow_up":
        base |= extra
    ready = validate(rec(1, **base))
    assert rules(ready) == [("expected_key_facts", "required_non_empty")]
    draft = validate(rec(1, status="draft", needs_verification=True, **base))
    assert draft.errors == []
    assert ("expected_key_facts", "required_non_empty") in rules(draft, "warning")


@pytest.mark.parametrize("behaviour", sorted(SOURCE_DOCS_REQUIRED))
def test_source_docs_rule_is_an_error_when_ready_and_a_warning_when_draft(behaviour: str) -> None:
    ready = validate(rec(1, expected_behaviour=behaviour, expected_source_docs=[]))
    assert rules(ready) == [("expected_source_docs", "required_non_empty")]
    draft = validate(
        rec(
            1,
            expected_behaviour=behaviour,
            expected_source_docs=[],
            status="draft",
            needs_verification=True,
        )
    )
    assert draft.errors == []
    assert ("expected_source_docs", "required_non_empty") in rules(draft, "warning")


def test_schemes_may_be_empty_only_for_an_out_of_scope_abstain() -> None:
    assert validate(abstain(1, categories=["out_of_scope"], expected_schemes=[])).issues == []
    in_scope = abstain(1, expected_schemes=[])  # category unanswerable: in scope
    assert rules(validate(in_scope)) == [("expected_schemes", "required_non_empty")]
    assert rules(validate(rec(1, expected_schemes=[]))) == [
        ("expected_schemes", "required_non_empty")
    ]
    draft = rec(1, expected_schemes=[], status="draft", needs_verification=True)
    assert validate(draft).errors == []
    assert ("expected_schemes", "required_non_empty") in rules(validate(draft), "warning")


def test_abstain_and_follow_up_may_have_empty_facts_docs_and_gold() -> None:
    r = validate(abstain(1), follow_up(2, expected_key_facts=["Asks one thing"]))
    assert r.issues == []


# ---------------------------------------------------------------- dataset warnings


def test_unlabelled_answerable_records_are_counted_in_one_warning() -> None:
    unlabelled = {"gold_chunk_ids": [], "gold_mode": None}
    r = validate(
        rec(1, **unlabelled),
        rec(
            2,
            expected_behaviour="per_scheme",
            status="draft",
            needs_verification=True,
            **unlabelled,
        ),
        abstain(3),
        follow_up(4),
        rec(5),
    )
    assert r.errors == []
    found = [i for i in r.warnings if i.rule == "unlabelled"]
    assert len(found) == 1
    message = found[0].message
    assert message.startswith("2 answerable record(s) not gold-labelled yet (ready 1, draft 1)")
    assert message.endswith(": d001, d002")
    assert sorted(ANSWERABLE) == [
        "answer",
        "answer_limited",
        "answer_with_staleness",
        "correct_premise",
        "per_scheme",
    ]


def test_draft_records_are_listed_in_one_warning() -> None:
    draft = {"status": "draft", "needs_verification": True}
    r = validate(rec(1, **draft), rec(2), rec(3, **draft))
    assert [i.message for i in r.warnings] == [
        "2 draft record(s), excluded from headline metrics: d001, d003"
    ]


def test_coverage_counts_total_ready_and_draft() -> None:
    draft = {"status": "draft", "needs_verification": True}
    r = validate(
        rec(1),
        rec(2, language="hi", script="Deva", categories=["list", "typos"], **draft),
        abstain(3, categories=["out_of_scope"], expected_schemes=[]),
        rec(
            4,
            expected_schemes=["pmay_u", "pmay_g"],
            expected_behaviour="per_scheme",
            gold_chunk_ids=[],
            gold_mode=None,
        ),
    )
    cov = coverage(r.records)
    assert cov["records"] == {"all": [4, 3, 1]}
    assert cov["language"] == {
        "en": [3, 3, 0],
        "hi": [1, 0, 1],
        "hi-Latn": [0, 0, 0],
        "hinglish": [0, 0, 0],
    }
    assert cov["behaviour"]["answer"] == [2, 1, 1] and cov["behaviour"]["follow_up"] == [0, 0, 0]
    assert cov["scheme"] == {"(none)": [1, 1, 0], "pmay_g": [1, 1, 0], "pmay_u": [3, 2, 1]}
    assert cov["category"]["single_fact"] == [2, 2, 0] and cov["category"]["typos"] == [1, 0, 1]
    assert cov["gold_mode"] == {"any": [2, 1, 1], "all": [0, 0, 0], "null": [2, 2, 0]}
    assert cov["answerable_gold"] == {"labelled": [2, 1, 1], "unlabelled": [1, 1, 0]}


# ---------------------------------------------------------------- files and CLI


def test_validation_does_not_change_the_file(tmp_path: Path) -> None:
    path = tmp_path / "dev.jsonl"
    path.write_bytes(to_bytes(rec(1), rec(1), "{bad", rec(2, gold_mode=None)))
    before = (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
    report = validate_file(path, "dev", known_chunks, known_docs)
    after = (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
    assert report.errors and before == after and report.sha256 == before[0]


def test_current_chunk_ids_reads_only_the_current_versions(settings) -> None:  # noqa: ANN001
    from ingestion.embed_index import chunks_path
    from ingestion.manifest import ManifestRow, append_row

    with pytest.raises(GoldIndexError, match="lists no documents"):
        current_chunk_ids(settings)
    for version in (1, 2):
        row = ManifestRow(
            doc_id="doc_urban",
            scheme_id="pmay_u",
            document_title="Test document",
            version=version,
            source_url="https://example.gov.in/doc_urban.pdf",
            downloaded_at="2026-11-03T06:00:00+00:00",
            content_hash=str(version) * 64,
        )
        append_row(settings.manifest_csv, row)
    with pytest.raises(GoldIndexError, match="doc_urban v2"):
        current_chunk_ids(settings)
    for version, chunk_id in ((1, A), (2, B)):
        path = chunks_path(settings.processed_dir / "doc_urban" / f"v{version}")
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps([{"chunk_id": chunk_id}]), encoding="utf-8")
    ids, source = current_chunk_ids(settings)
    assert ids == {B} and source.startswith("1 current chunks in 1 documents")


def test_checked_in_schema_matches_the_model() -> None:
    assert SCHEMA_PATH.read_text(encoding="utf-8") == schema_json()
    schema = json.loads(schema_json())
    assert schema["additionalProperties"] is False
    assert schema["required"] == list(EvalQuestion.model_fields)
    assert {"type": "null"} in schema["properties"]["gold_mode"]["anyOf"]


def test_test_split_has_no_default_file_and_must_live_outside_the_repo(tmp_path: Path) -> None:
    assert eval_path("dev", None) == DEV_PATH
    with pytest.raises(ValueError, match="pass --file"):
        eval_path("test", None)
    with pytest.raises(ValueError, match="inside the repository"):
        eval_path("test", PROJECT_ROOT / "eval" / "test.jsonl")
    outside = tmp_path / "test.jsonl"
    assert eval_path("test", outside) == outside


def test_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = tmp_path / "t.jsonl"
    good.write_bytes(to_bytes(abstain(1, id="t001")))
    assert main(["--split", "test", "--file", str(good)]) == 0
    assert "Result: PASS (0 errors, 0 warnings)" in capsys.readouterr().out

    bad = tmp_path / "bad.jsonl"
    bad.write_bytes(to_bytes("{bad", abstain(2)))
    assert main(["--file", str(bad)]) == 1
    out = capsys.readouterr().out
    assert "Errors: 1" in out and "line 1 | - | json" in out

    with pytest.raises(SystemExit):
        main(["--split", "test"])
    with pytest.raises(SystemExit):
        main(["--file", str(tmp_path / "missing.jsonl")])
