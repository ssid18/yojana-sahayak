"""Chunking rules (D8 + step 3 decisions). Fake word-count tokenizer: no model, no download."""

import csv

from app.config import Settings
from ingestion.chunk import (
    CHUNKER_VERSION,
    ChunkSettings,
    chunk_document,
    make_chunk_id,
    normalize_document,
    validate_chunks,
)
from ingestion.download import register_manual
from ingestion.parse import Block, ParsedDocument, ParsedPage, parse_with_pymupdf
from ingestion.run import cmd_chunk, parse_documents
from ingestion.sources import COLUMNS, SourceRecord
from tests.helpers import FILLER, SAMPLE_TABLE, make_pdf


def words(text: str) -> int:
    return len(text.split())


CFG = ChunkSettings(
    max_tokens=40, table_intro_max_tokens=12, heading_max_tokens=8, tiny_section_tokens=15
)
SOURCE = SourceRecord(
    doc_id="doc_a",
    scheme_id="pmay_u",
    document_title="Test Doc A",
    source_url="https://example.gov.in/a.pdf",
    doc_type="guideline",
    expect_tables=True,
    status="approved",
)


def doc(*pages: list[tuple[str, str]]) -> ParsedDocument:
    parsed = []
    for n, blocks in enumerate(pages, start=1):
        parsed.append(
            ParsedPage(
                page_no=n, blocks=[Block(kind=k, text=t, page_no=n, page_end=n) for k, t in blocks]
            )
        )
    return ParsedDocument(doc_id="doc_a", parser="docling", pdf_page_count=len(pages), pages=parsed)


def sentence(i: int, n_words: int = 10) -> str:
    return " ".join(f"w{i}x{j}" for j in range(n_words - 1)) + " end."


def table_md(n_rows: int, cell_words: int = 2) -> str:
    cell = " ".join(["cell"] * cell_words)
    lines = ["|   Name   |   Value   |", "|----------|-----------|"]
    lines += [f"|   row{i}   |   {cell} {i}   |" for i in range(n_rows)]
    return "\n".join(lines)


def run(parsed: ParsedDocument, version: int = 1):
    chunks = chunk_document(parsed, SOURCE, version, words, CFG)
    assert validate_chunks(parsed, SOURCE, chunks, words, CFG) == []
    return chunks


# ---------------------------------------------------------------- ids


def test_chunk_id_formula_includes_chunker_version() -> None:
    assert make_chunk_id("doc_a", 1, 1, 0) == make_chunk_id("doc_a", 1, 1, 0)
    ids = {
        make_chunk_id("doc_a", 1, 1, 0),
        make_chunk_id("doc_a", 2, 1, 0),
        make_chunk_id("doc_a", 1, 2, 0),
        make_chunk_id("doc_a", 1, 1, 1),
    }
    assert len(ids) == 4 and all(len(i) == 16 for i in ids)


def test_rechunking_is_deterministic_and_version_specific() -> None:
    parsed = doc([("heading", "Intro"), ("text", sentence(1)), ("text", sentence(2))])
    first, again, v2 = run(parsed), run(parsed), run(parsed, version=2)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in again]
    assert not {c.chunk_id for c in first} & {c.chunk_id for c in v2}
    assert all(c.chunker_version == CHUNKER_VERSION for c in first)


# ---------------------------------------------------------------- sections


def test_chunks_never_cross_headings_and_headings_combine() -> None:
    parsed = doc(
        [("heading", "Part One"), ("heading", "Eligibility"), ("text", sentence(1))],
        [("heading", "Part Two"), ("text", sentence(2))],
    )
    chunks = run(parsed)
    assert [(c.section, c.page_start) for c in chunks] == [
        ("Part One > Eligibility", 1),
        ("Part Two", 2),
    ]
    assert chunks[0].context_header == (
        "Scheme: PMAY-U 2.0 (Pradhan Mantri Awas Yojana - Urban 2.0) | Document: Test Doc A | "
        "Section: Part One > Eligibility"
    )
    assert "Part Two" not in chunks[0].text  # heading text lives in the header, not the body


def test_heading_without_body_is_not_a_chunk() -> None:
    chunks = run(doc([("heading", "Lonely heading"), ("heading", "Next"), ("text", sentence(1))]))
    assert len(chunks) == 1 and chunks[0].section == "Lonely heading > Next"


def test_overlong_heading_starts_a_new_section_and_keeps_its_text() -> None:
    long_heading = "Process flow for the deletion module of the fictional test survey under Test Scheme Alpha"  # 15 words > heading_max_tokens (8)
    chunks = run(
        doc(
            [
                ("heading", "Copy to"),
                ("text", sentence(1)),
                ("heading", long_heading),
                ("text", sentence(2)),
            ]
        )
    )
    assert [c.section for c in chunks] == [
        "Copy to",
        "Process flow for the deletion module of the fictional test survey under …",
    ]  # the previous section label does not run on
    assert chunks[1].text.startswith(long_heading)  # full text kept as prose


def test_headings_before_an_overlong_heading_are_kept() -> None:
    # Title page: short headings, then an over-long one, as on the PM-KISAN cover.
    long_heading = (
        "Ministry of Testing Department of Fictional Affairs and Imaginary Welfare Programmes"
    )
    chunks = run(
        doc(
            [
                ("heading", "Test Scheme Alpha"),
                ("heading", "Operational Guidelines"),
                ("heading", long_heading),
                ("text", sentence(1)),
            ]
        )
    )
    assert chunks[0].section == "Test Scheme Alpha > Operational Guidelines"
    assert chunks[0].text == "Test Scheme Alpha\nOperational Guidelines"


def test_trailing_headings_at_end_of_document_are_kept() -> None:
    chunks = run(doc([("text", sentence(1)), ("heading", "Annexure"), ("heading", "Formats")]))
    assert chunks[-1].text == "Annexure\nFormats"


def test_long_runs_of_headings_lose_nothing() -> None:
    title_page = [("heading", f"Title line {i}") for i in range(5)]
    chunks = run(doc([*title_page, ("text", sentence(1))]))
    assert chunks[0].section == " > ".join(f"Title line {i}" for i in range(5))


# ---------------------------------------------------------------- prose packing


def test_prose_packs_to_budget_without_overlap_and_spans_pages() -> None:
    parsed = doc(
        [("text", sentence(i)) for i in range(3)], [("text", sentence(i)) for i in range(3, 6)]
    )
    chunks = run(parsed)
    assert all(c.token_count <= CFG.max_tokens for c in chunks)
    assert [c.token_count for c in chunks] == [40, 20]  # 4 blocks of 10 words, then 2
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 2)
    assert sum(c.token_count for c in chunks) == 60  # no overlap


def test_long_paragraph_splits_at_sentences_then_words() -> None:
    paragraph = " ".join(sentence(i, 15) for i in range(4))  # 60 words, 4 sentences
    giant = " ".join(f"g{i}" for i in range(95))  # one 95-word "sentence"
    chunks = run(doc([("text", paragraph), ("text", giant)]))
    assert all(c.token_count <= CFG.max_tokens for c in chunks)
    assert chunks[0].text.endswith("end.")  # sentence boundary respected


# ---------------------------------------------------------------- tables


def test_small_table_is_one_chunk_with_its_intro_line_moved_in() -> None:
    parsed = doc(
        [
            ("heading", "Income"),
            ("text", sentence(1)),
            ("text", "Table 1: categories are as follows:"),
            ("table", table_md(3)),
        ]
    )
    chunks = run(parsed)
    prose, table = chunks
    assert table.content_type == "table" and table.table_part is None
    assert table.text.startswith("Table 1: categories are as follows:\n\n| Name | Value |")
    assert "Table 1" not in prose.text  # moved, not duplicated
    assert "   " not in table.text  # padding collapsed


def test_oversized_table_splits_between_rows_repeating_header_and_intro() -> None:
    parsed = doc([("text", "Annexure: assistance by category."), ("table", table_md(30))])
    chunks = run(parsed)
    assert len(chunks) > 1 and all(c.content_type == "table" for c in chunks)
    assert [c.table_part for c in chunks] == [
        f"{i}/{len(chunks)}" for i in range(1, len(chunks) + 1)
    ]
    rows_seen = []
    for c in chunks:
        intro, table = c.text.split("\n\n")
        lines = table.splitlines()
        assert intro == "Annexure: assistance by category."
        assert lines[:2] == ["| Name | Value |", "|---|---|"]
        assert all(line.startswith("|") and line.endswith("|") for line in lines)
        assert c.token_count <= CFG.max_tokens
        rows_seen += lines[2:]
    assert rows_seen == [
        f"| row{i} | cell cell {i} |" for i in range(30)
    ]  # every row once, in order


def test_single_oversized_row_is_kept_whole_and_flagged() -> None:
    huge_row = "| big | " + " ".join(["word"] * 60) + " |"
    md = "| Name | Value |\n|---|---|\n| row0 | a |\n" + huge_row + "\n| row2 | b |"
    chunks = run(doc([("table", md)]))
    flagged = [c for c in chunks if c.oversized_row]
    assert len(flagged) == 1 and huge_row in flagged[0].text
    assert flagged[0].text.splitlines()[0] == "| Name | Value |"


# ---------------------------------------------------------------- validation


def test_validation_detects_lost_text_and_broken_rows() -> None:
    # 20 words: longer than the intro limit, so it stays a separate prose chunk
    parsed = doc([("text", sentence(1, 20)), ("table", table_md(2))])
    chunks = chunk_document(parsed, SOURCE, 1, words, CFG)
    chunks[0].text = "tampered"
    chunks[1].text = chunks[1].text.replace("| row1 | cell cell 1 |", "| row1 | cell")
    problems = validate_chunks(parsed, SOURCE, chunks, words, CFG)
    assert any("text missing" in p for p in problems)
    assert any("not whole rows" in p for p in problems) and any(
        "table row(s) missing" in p for p in problems
    )


# ---------------------------------------------------------------- dry-run command


def _setup(settings: Settings) -> SourceRecord:
    record = SOURCE.model_copy(update={"expect_tables": False})
    settings.sources_csv.parent.mkdir(parents=True, exist_ok=True)
    with settings.sources_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerow(
            {
                k: str(v).lower() if isinstance(v, bool) else v
                for k, v in record.model_dump().items()
            }
        )
    make_pdf(record.raw_path(settings.raw_dir), [FILLER, FILLER], table=SAMPLE_TABLE)
    register_manual(record, settings.raw_dir)
    parse_documents(settings, [record], (("pymupdf", parse_with_pymupdf),))
    return record


def test_dry_run_writes_chunks_and_report(settings: Settings) -> None:
    _setup(settings)
    assert cmd_chunk(settings, None, count=words) == 0
    assert (settings.processed_dir / "doc_a" / "v1" / f"chunks_c{CHUNKER_VERSION}.json").exists()
    (report,) = settings.reports_dir.glob("chunk_*.md")
    text = report.read_text(encoding="utf-8")
    assert "| doc_a | pmay_u | 1 |" in text and "### Table samples" in text


def test_dry_run_refuses_a_file_changed_since_parse(settings: Settings) -> None:
    record = _setup(settings)
    make_pdf(record.raw_path(settings.raw_dir), [FILLER])  # replaced after parsing
    assert cmd_chunk(settings, None, count=words) == 1
    assert not (
        settings.processed_dir / "doc_a" / "v1" / f"chunks_c{CHUNKER_VERSION}.json"
    ).exists()


# ---------------------------------------------------------------- tiny sibling sections


def steps(numbers, words_each: int = 5, prefix: str = "Step") -> list[tuple[str, str]]:
    blocks = []
    for n in numbers:
        blocks += [("heading", f"{prefix} {n}:"), ("text", sentence(n, words_each))]
    return blocks


def test_consecutive_tiny_steps_merge_into_a_labelled_range() -> None:
    parsed = doc([("heading", "Purpose"), ("text", sentence(0, 30)), *steps(range(3, 8))])
    chunks = run(parsed)
    assert [c.section for c in chunks] == ["Purpose", "Step 3 – Step 7"]
    merged = chunks[1]
    assert merged.merged_sections == 5 and merged.token_count <= CFG.max_tokens
    for n in range(3, 8):  # every step heading and body kept once, in order
        assert merged.text.count(f"Step {n}:") == 1 and sentence(n, 5) in merged.text
    assert merged.text.index("Step 3:") < merged.text.index("Step 7:")


def test_merging_stops_at_the_token_budget() -> None:
    chunks = run(doc(steps(range(1, 10), words_each=12)))  # 14 tokens each incl. heading
    assert len(chunks) > 1 and all(c.token_count <= CFG.max_tokens for c in chunks)
    assert sum(c.merged_sections for c in chunks) == 9
    assert chunks[0].section == "Step 1 – Step 2"


def test_never_merges_across_parent_headings() -> None:
    parsed = doc([("heading", "Part A"), *steps([1, 2]), ("heading", "Part B"), *steps([1])])
    chunks = run(parsed)
    assert [c.section for c in chunks] == ["Step 1 – Step 2", "Part B > Step 1:"]
    assert chunks[0].text.startswith("Part A\nStep 1:")  # the parent heading is kept


def test_never_merges_across_hierarchy_levels() -> None:
    parsed = doc(
        [
            ("heading", "1.1 Scope"),
            ("text", sentence(1, 5)),
            ("heading", "1.1.1 Detail"),
            ("text", sentence(2, 5)),
            ("heading", "1.1.2 More"),
            ("text", sentence(3, 5)),
        ]
    )
    chunks = run(parsed)
    assert [c.section for c in chunks] == ["1.1 Scope", "1.1.1 Detail – 1.1.2 More"]


def test_large_sections_tables_and_unnumbered_headings_are_never_merged() -> None:
    parsed = doc(
        [
            *steps([3]),
            ("heading", "Step 4:"),
            ("text", sentence(4, 30)),
            *steps([5]),
            ("heading", "Note"),
            ("text", sentence(6, 5)),
            ("heading", "Note"),
            ("text", sentence(7, 5)),
            ("heading", "Step 8:"),
            ("table", table_md(1)),
            *steps([9]),
        ]
    )
    sections = [c.section for c in run(parsed)]
    assert sections == ["Step 3:", "Step 4:", "Step 5:", "Note", "Note", "Step 8:", "Step 9:"]


# ---------------------------------------------------------------- year ranges


def test_year_range_with_lost_dash_is_restored_and_logged() -> None:
    parsed = doc(
        [("text", "modified exclusion criteria for this phase (20242029). " + sentence(1))]
    )
    normalized, log = normalize_document(parsed)
    assert "(2024–2029)" in normalized.pages[0].blocks[0].text
    assert [(n.doc_id, n.page_no, n.original, n.replacement) for n in log] == [
        ("doc_a", 1, "20242029", "2024–2029")
    ]
    assert "(2024–2029)" in run(parsed)[0].text


def test_other_numbers_are_not_touched() -> None:
    untouched = "20292024 12345678 M-12016 e-390634 Tel 24011663 1202420290 20242029A 2024/20292030 2019.20202021"
    normalized, log = normalize_document(doc([("text", untouched)]))
    assert log == [] and normalized.pages[0].blocks[0].text == untouched


# ---------------------------------------------------------------- lists kept whole

LEAD = "the following cases apply here:"  # 5 words, ends with ':'


def items(n: int, words_each: int, start: int = 100) -> list[tuple[str, str]]:
    return [("list_item", sentence(start + i, words_each)) for i in range(n)]


def chunk_holding(chunks, text: str):
    found = [c for c in chunks if text in c.text]
    assert len(found) == 1, f"{text!r} in {len(found)} chunks"
    return found[0]


def test_list_may_finish_up_to_ten_percent_over_budget() -> None:
    assert CFG.list_max_tokens == 44
    # 19 prose + 5 lead-in + 4 x 5 items = 44 tokens: over 40 but within the ceiling.
    parsed = doc([("text", sentence(0, 19)), ("text", LEAD), *items(4, 5)])
    chunks = run(parsed)
    assert len(chunks) == 1
    assert chunks[0].token_count == 44
    assert chunks[0].overflow_reason == "list of 4 items kept whole with its lead-in"


def test_list_that_does_not_fit_starts_a_new_chunk_with_its_lead_in() -> None:
    # 30 prose, then lead-in + 2 x 19 = 43 tokens: new chunk, kept whole, flagged.
    parsed = doc([("text", sentence(0, 30)), ("text", LEAD), *items(2, 19)])
    chunks = run(parsed)
    assert [c.token_count for c in chunks] == [30, 43]
    assert chunks[1].text.startswith(LEAD) and chunks[1].overflow_reason
    assert chunks[0].overflow_reason is None


def test_list_within_budget_needs_no_exception() -> None:
    parsed = doc([("text", sentence(0, 30)), ("text", LEAD), *items(3, 10)])
    chunks = run(parsed)
    assert [c.token_count for c in chunks] == [30, 35]
    assert chunks[1].text.startswith(LEAD)
    assert all(c.overflow_reason is None for c in chunks)


def test_list_too_long_even_with_tolerance_splits_only_between_items() -> None:
    parsed = doc([("text", sentence(0, 30)), ("text", LEAD), *items(6, 10)])
    chunks = run(parsed)
    assert [c.token_count for c in chunks] == [30, 35, 30]
    assert chunks[1].text.startswith(LEAD)  # the lead-in stays with the list
    for i in range(6):  # every item whole, in exactly one chunk
        chunk_holding(chunks, sentence(100 + i, 10))
    assert all(c.overflow_reason is None for c in chunks)


def test_items_without_a_lead_in_are_packed_normally() -> None:
    parsed = doc([("text", sentence(0, 30)), ("text", "no colon here."), *items(3, 5)])
    chunks = run(parsed)
    assert all(c.token_count <= CFG.max_tokens and c.overflow_reason is None for c in chunks)


def test_validation_rejects_overflow_without_reason_or_past_the_ceiling() -> None:
    parsed = doc([("text", sentence(0, 19)), ("text", LEAD), *items(4, 5)])
    (chunk,) = run(parsed)
    no_reason = chunk.model_copy(update={"overflow_reason": None})
    too_big = chunk.model_copy(update={"token_count": 45})
    for bad in (no_reason, too_big):
        assert any("over budget" in p for p in validate_chunks(parsed, SOURCE, [bad], words, CFG))


# ---------------------------------------------------------------- parent stubs


def test_annexure_stub_folds_into_its_first_childs_label() -> None:
    parsed = doc(
        [
            ("heading", "Annexure-3"),
            ("text", "(Para 4.4 of the Guidelines)"),
            ("heading", "Survey Form"),
            ("table", table_md(30)),  # split into several pieces
        ]
    )
    chunks = run(parsed)
    label = "Annexure-3 (Para 4.4 of the Guidelines) > Survey Form"
    assert len(chunks) > 1 and all(c.section == label for c in chunks)
    assert all(c.folded_parent == "Annexure-3 (Para 4.4 of the Guidelines)" for c in chunks)
    assert all(label in c.context_header for c in chunks)
    assert not any("Para 4.4" in c.text for c in chunks)  # the body is untouched
    assert all(c.token_count <= CFG.max_tokens for c in chunks)


def test_stub_is_not_folded_into_a_sibling_or_when_its_body_is_large() -> None:
    parsed = doc(
        [
            ("heading", "Annexure-1A"),
            ("text", "(Para 1.7 of the Guidelines)"),
            ("heading", "Annexure-1B"),  # a sibling, not a child
            ("text", sentence(1, 20)),
            ("heading", "Annexure-2"),
            ("text", sentence(2, 20)),  # not a stub: 20 tokens >= 15
            ("heading", "Some Form"),
            ("text", sentence(3, 20)),
        ]
    )
    chunks = run(parsed)
    assert [c.section for c in chunks] == ["Annexure-1A", "Annexure-1B", "Annexure-2", "Some Form"]
    assert all(c.folded_parent is None for c in chunks)


def test_only_annexure_stubs_fold() -> None:
    parsed = doc([*steps([3]), ("heading", "Some Form"), ("text", sentence(9, 20))])
    assert [c.section for c in run(parsed)] == ["Step 3:", "Some Form"]
