"""Quote, clause and page checks. The real documents are not in the repository, so the checks
against them run only where they are present; the checker itself is always tested."""

import pytest

from app.eligibility.loader import DATA_DIR, load_rules
from app.eligibility.schema import Source
from app.eligibility.source_check import (
    check_rules,
    check_source,
    clause_matches,
    follows_numbering,
    normalise,
    page_text,
)

DOC = "a_document"
CHUNK = {
    "chunk_id": "0123456789abcdef",
    "page_start": 1,
    "page_end": 2,
    "text": "All Persons who paid Income Tax. Doctors and Engineers who practise. Families "
    "living abroad are out. The farmer's land must be in the record. Continued on the next page",
}
PAGES = [
    page_text(
        "1\n\n4 \nExclusions\n4.1 \nThe following are not eligible:\n"
        "(a) \nInstitutions of every kind; and\n"
        "(b) \nFamilies with a member in these groups:\n"
        "i) Former and present holders of posts\n"
        "v) All Persons who paid\nIncome Tax.\n"
        "vi) Doctors and Engineers\nwho practise. Continued on"
    ),
    page_text(
        "2\nthe next page it says more about practice\n"
        "(c) Families living abroad are out.\n"
        "4.2 \nThe farmer’s land must be\nin the record.\n"
        "01.02.2019. However, this date is not numbering at all\n"
    ),
]


def source(page: int, clause: str, markers: list[str], quote: str, **extra) -> Source:
    return Source(
        doc_id=DOC,
        page=page,
        clause=clause,
        markers=markers,
        chunk_id=CHUNK["chunk_id"],
        quote=quote,
        **extra,
    )


TAX = "All Persons who paid Income Tax."


@pytest.mark.parametrize(
    "good",
    [
        source(1, "4.1(b)(v)", ["4.1", "(b)", "v)"], TAX),
        source(1, "cl. 4.1(b)(v)", ["4.1", "(b)", "v)"], TAX),
        source(1, "4.1(b)(v)", ["4.1", "(b)", "v)"], TAX, printed_page=1),
        source(1, "4.1(b)(vi)", ["4.1", "(b)", "vi)"], "Doctors and Engineers who practise."),
        source(2, "4.1(c)", ["4.1", "(c)"], "Families living abroad are out."),
        source(2, "4.2", ["4.2"], "The farmer's land must be in the record."),
        source(2, "somewhere", [], "Families living abroad are out."),
    ],
)
def test_correct_citations_pass(good: Source) -> None:
    assert check_source(good, CHUNK, PAGES) == []


@pytest.mark.parametrize(
    ("bad", "problem"),
    [
        (source(1, "4.1(b)(v)", ["4.1", "(b)", "v)"], "All Persons who paid Wealth Tax."), "quote is not in chunk"),
        (source(1, "4.1(b)(v)", ["4.1", "(b)", "v)"], "All persons who paid income tax."), "quote is not on page"),
        (source(2, "4.1(b)(v)", ["4.1", "(b)", "v)"], TAX), "quote is not on page 2"),
        (source(3, "4.1(b)(v)", ["4.1", "(b)", "v)"], TAX), "no page 3"),
        (source(3, "4.1(b)(v)", ["4.1", "(b)", "v)"], TAX), "outside chunk"),
        (source(1, "4.1(b)(vi)", ["4.1", "(b)", "vi)"], TAX), "is not in ['4.1', '(b)', 'vi)']"),
        (source(1, "4.1(b)(i)", ["4.1", "(b)", "i)"], TAX), "is not in"),
        (source(1, "4.1(a)(v)", ["4.1", "(a)", "v)"], TAX), "is not in"),
        (source(1, "4.2(b)(v)", ["4.2", "(b)", "v)"], TAX), "is not in"),
        (source(1, "4.1(b)", ["4.1", "(b)"], TAX), "is not in"),
        (source(2, "4.1(b)", ["4.1", "(b)"], "Families living abroad are out."), "is not in"),
        (source(2, "4.1", ["4.1"], "The farmer's land must be in the record."), "is not in"),
        (source(1, "4.1(b)(vi)", ["4.1", "(b)", "v)"], TAX), "does not match"),
        (source(1, "5.1(b)(v)", ["4.1", "(b)", "v)"], TAX), "does not match"),
        (source(1, "4.1(b)(v)", ["4.1", "(b)", "v)"], TAX, printed_page=7), "does not print"),
        (source(1, "4.1(b)(v)", ["4.1", "(b)", "v)"], "Institutions of every kind"), "not in chunk"),
    ],
)  # fmt: skip
def test_wrong_citations_are_reported(bad: Source, problem: str) -> None:
    assert any(problem in p for p in check_source(bad, CHUNK, PAGES))


def test_missing_chunk_is_reported() -> None:
    good = source(1, "4.1(b)(v)", ["4.1", "(b)", "v)"], TAX)
    assert check_source(good, None, PAGES) == ["chunk 0123456789abcdef not found"]


def test_dates_and_page_numbers_are_not_numbering() -> None:
    assert [m for _, m in PAGES[0].markers] == ["4.1", "(a)", "(b)", "i)", "v)", "vi)"]
    assert [m for _, m in PAGES[1].markers] == ["(c)", "4.2"]


def test_numbering_continues_over_a_page_break() -> None:
    carried = {**CHUNK, "text": "the next page it says more about practice"}
    quote = "the next page it says more about practice"
    good = source(2, "4.1(b)(vi)", ["4.1", "(b)", "vi)"], quote)
    assert check_source(good, carried, PAGES) == []
    bad = source(2, "4.1(b)(v)", ["4.1", "(b)", "v)"], quote)
    assert check_source(bad, carried, PAGES) != []


@pytest.mark.parametrize(
    ("wanted", "before", "ok"),
    [
        (["4.1", "(b)", "v)"], ["v)", "i)", "(b)", "(a)", "4.1"], True),
        (["4.1", "(a)", "v)"], ["v)", "i)", "(b)", "(a)", "4.1"], False),
        (["4.1", "(b)", "i)"], ["v)", "i)", "(b)", "(a)", "4.1"], False),
        (["2.", "(iii)", "a."], ["a.", "(iii)", "(ii)", "(i)", "2."], True),
        (["2.", "(ii)", "a."], ["a.", "(iii)", "(ii)", "(i)", "2."], False),
        (["4.1", "v)"], ["v)"], False),
        (["4.1"], [], False),
    ],
)
def test_follows_numbering(wanted: list[str], before: list[str], ok: bool) -> None:
    assert follows_numbering(wanted, before) is ok


@pytest.mark.parametrize(
    ("clause", "markers", "ok"),
    [
        ("4.1(b)(iii)", ["4.1", "(b)", "iii)"], True),
        ("5.4.5(iv)", ["5.4.5", "iv."], True),
        ("para 2(iii)(a)", ["2.", "(iii)", "a."], True),
        ("Annexure-2A item 4", ["4."], True),
        ("4.1(b)(iv)", ["4.1", "(b)", "iii)"], False),
        ("5.4.4(iv)", ["5.4.5", "iv."], False),
        ("para 2(iii)(b)", ["2.", "(iii)", "a."], False),
    ],
)
def test_clause_matches(clause: str, markers: list[str], ok: bool) -> None:
    assert clause_matches(clause, markers) is ok


def test_normalise() -> None:
    assert normalise("veriﬁed  by\nthe “State” – farmer’s") == 'verified by the "State" - farmer\'s'


# ---------------------------------------------------------------- the real documents


@pytest.mark.parametrize("scheme", ["pm_kisan", "pmay_u", "pmay_g"])
def test_every_rule_is_where_it_says(scheme: str) -> None:
    rules = load_rules(scheme).rules
    for document in rules.documents:
        pdf = DATA_DIR / "raw" / scheme / f"{document.doc_id}.pdf"
        chunks = DATA_DIR / "processed" / document.doc_id / f"v{document.version}"
        if not pdf.exists() or not chunks.exists():
            pytest.skip("source documents are not on this machine")
    assert check_rules(rules) == []
