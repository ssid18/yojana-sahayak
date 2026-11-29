"""Check every rule's quote, clause and page against the source documents.

    python -m app.eligibility.source_check

For each cited passage: the PDF is the indexed one (same hash); the quote is in the cited
chunk, and on the cited PDF page; the printed page number is right; and the numbering that
precedes the quote in the PDF is the cited clause. Needs the PDFs and chunk files, which are
not in the repository.
"""

import hashlib
import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from app.eligibility.loader import DATA_DIR, parse_rules
from app.eligibility.schema import RuleFile, Source

_MARKER = re.compile(
    r"(\d{1,2}(?:\.\d{1,2}){1,2}|\d{1,2}\.|\([a-z]{1,5}\)|[ivx]{1,5}[.)]|[a-z][.)])(?=\s|$)"
)
_PUNCTUATION = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


def normalise(text: str) -> str:
    """Same words, whatever the line breaks, ligatures and quote marks."""
    text = unicodedata.normalize("NFKC", text).replace("­", "").translate(_PUNCTUATION)
    return " ".join(text.split())


def _style(marker: str) -> str:
    """Numbering level of a marker: "4.1", "4.", "(b)", "iii)" or "iii."."""
    if re.fullmatch(r"\d+(\.\d+)+", marker):
        return "n.n"
    if marker[0].isdigit():
        return "n."
    return "()" if marker[0] == "(" else marker[-1]


@dataclass(frozen=True)
class PageText:
    text: str  # normalised
    markers: tuple[tuple[int, str], ...]  # (offset in text, marker), at line starts
    lines: tuple[str, ...]


def page_text(raw: str) -> PageText:
    parts: list[str] = []
    markers: list[tuple[int, str]] = []
    length = 0
    for line in filter(None, (normalise(x) for x in raw.splitlines())):
        if match := _MARKER.match(line):
            markers.append((length, match.group(1)))
        parts.append(line)
        length += len(line) + 1
    return PageText(" ".join(parts), tuple(markers), tuple(parts))


def preceding(pages: list[PageText], page: int, offset: int) -> list[str]:
    """Markers before a position, nearest first, through the document."""
    here = [m for at, m in pages[page - 1].markers if at <= offset]
    before = [m for p in pages[: page - 1] for _, m in p.markers]
    return [*reversed(here), *reversed(before)]


def follows_numbering(wanted: list[str], before: list[str]) -> bool:
    """True if the nearest marker is the last wanted one and, for each outer level, the
    nearest marker of that level is the wanted one."""
    if not before or before[0] != wanted[-1]:
        return False
    rest = before[1:]
    for marker in reversed(wanted[:-1]):
        at = next((i for i, m in enumerate(rest) if _style(m) == _style(marker)), None)
        if at is None or rest[at] != marker:
            return False
        rest = rest[at + 1 :]
    return True


def clause_matches(clause: str, markers: list[str]) -> bool:
    """The cited clause ends with the numbering: "4.1(b)(iii)" and ["4.1", "(b)", "iii)"]."""
    plain = re.sub(r"[^a-z0-9.]", "", clause.lower())
    return plain.endswith("".join(m.strip("().") for m in markers))


def check_source(source: Source, chunk: dict | None, pages: list[PageText]) -> list[str]:
    problems: list[str] = []
    quote = normalise(source.quote)
    if chunk is None:
        problems.append(f"chunk {source.chunk_id} not found")
    else:
        if not chunk["page_start"] <= source.page <= chunk["page_end"]:
            problems.append(f"page {source.page} is outside chunk {source.chunk_id}")
        if quote not in normalise(chunk["text"]):
            problems.append(f"quote is not in chunk {source.chunk_id}")
    if source.page > len(pages):
        return [*problems, f"the document has no page {source.page}"]
    page = pages[source.page - 1]
    offsets = [m.start() for m in re.finditer(re.escape(quote), page.text)]
    if not offsets:
        problems.append(f"quote is not on page {source.page}")
    printed = source.printed_page
    if printed is not None and str(printed) not in page.lines:
        problems.append(f"page {source.page} does not print the number {printed}")
    if source.markers:
        if not clause_matches(source.clause, source.markers):
            problems.append(f"clause {source.clause!r} does not match {source.markers}")
        if offsets and not any(
            follows_numbering(source.markers, preceding(pages, source.page, o)) for o in offsets
        ):
            problems.append(f"quote on page {source.page} is not in {source.markers}")
    return problems


def load_document(
    rules: RuleFile, doc_id: str, data_dir: Path
) -> tuple[dict[str, dict], list[PageText]]:
    """Chunks by id, and the text of every page. FileNotFoundError if not on this machine."""
    import pymupdf

    document = next(d for d in rules.documents if d.doc_id == doc_id)
    folder = data_dir / "processed" / doc_id / f"v{document.version}"
    chunks = json.loads((folder / "chunks_c1.json").read_text(encoding="utf-8"))
    pdf = data_dir / "raw" / rules.scheme_id / f"{doc_id}.pdf"
    data = pdf.read_bytes()
    if hashlib.sha256(data).hexdigest() != document.content_hash:
        raise ValueError(f"{pdf.name} is not the indexed version")
    with pymupdf.open(stream=data, filetype="pdf") as opened:
        pages = [page_text(page.get_text("text")) for page in opened]
    return {c["chunk_id"]: c for c in chunks}, pages


def check_rules(rules: RuleFile, data_dir: Path = DATA_DIR) -> list[str]:
    documents = {d.doc_id: load_document(rules, d.doc_id, data_dir) for d in rules.documents}
    problems = []
    for item in [*rules.all_leaves(), *rules.caveats]:
        for source in item.sources:
            chunks, pages = documents[source.doc_id]
            for problem in check_source(source, chunks.get(source.chunk_id), pages):
                problems.append(f"{item.id} ({source.clause}): {problem}")
    return problems


def main() -> int:
    bad = 0
    for path in sorted((DATA_DIR / "rules").glob("pm*.json")):
        rules = parse_rules(path)
        problems = check_rules(rules)
        cited = sum(len(x.sources) for x in [*rules.all_leaves(), *rules.caveats])
        print(f"{rules.scheme_id}: {cited} passages, {len(problems)} problems")
        for problem in problems:
            print(f"  {problem}")
        bad += len(problems)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
