"""Parse a PDF into page-numbered blocks (headings, text, list items, markdown tables).

Docling is tried first. If it errors, times out or reports partial success, PyMuPDF
takes over (its `find_tables()` keeps tables) and the fallback is recorded so the
quality gate can warn about it. Nothing here decides whether a document is good
enough; that is the quality gate's job.
"""

from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Literal

import pymupdf
from pydantic import BaseModel, Field

BlockKind = Literal["heading", "text", "list_item", "table"]
ParserName = Literal["docling", "pymupdf"]


class Block(BaseModel):
    kind: BlockKind
    text: str
    page_no: int  # 1-based
    page_end: int  # same as page_no unless the block (e.g. a table) spans pages
    level: int | None = None  # heading level, if known


class ParsedPage(BaseModel):
    page_no: int
    blocks: list[Block] = Field(default_factory=list)

    def char_count(self) -> int:
        return sum(len("".join(b.text.split())) for b in self.blocks)


class ParsedDocument(BaseModel):
    doc_id: str
    parser: ParserName
    pdf_page_count: int
    pages: list[ParsedPage]
    pdf_metadata: dict[str, str] = Field(default_factory=dict)

    @property
    def table_count(self) -> int:
        return sum(1 for p in self.pages for b in p.blocks if b.kind == "table")

    @property
    def heading_count(self) -> int:
        return sum(1 for p in self.pages for b in p.blocks if b.kind == "heading")

    def all_text(self) -> str:
        return "\n".join(b.text for p in self.pages for b in p.blocks)


class ParseOutcome(BaseModel):
    """Result of trying every parser. `document` is None if all of them failed."""

    doc_id: str
    document: ParsedDocument | None
    pdf_page_count: int | None
    errors: list[str]  # one entry per parser that failed, in order tried


# A page parser takes (pdf path, ocr flag, timeout seconds) and returns pages.
PageParser = tuple[ParserName, Callable[[Path, bool, float], list[ParsedPage]]]


class ParserError(Exception):
    pass


# ---------------------------------------------------------------- Docling


@lru_cache(maxsize=2)
def _docling_converter(ocr: bool, timeout_s: float):  # noqa: ANN202 (docling type, lazy import)
    # Imported lazily: loading Docling pulls in torch and layout models.
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(
        do_ocr=ocr,
        do_table_structure=True,
        document_timeout=timeout_s,
    )
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


def parse_with_docling(path: Path, ocr: bool, timeout_s: float) -> list[ParsedPage]:
    from docling.datamodel.base_models import ConversionStatus
    from docling_core.types.doc import ListItem, SectionHeaderItem, TableItem, TextItem, TitleItem

    result = _docling_converter(ocr, timeout_s).convert(path, raises_on_error=False)
    if result.status != ConversionStatus.SUCCESS:
        details = "; ".join(str(e.error_message) for e in result.errors) or "no details"
        raise ParserError(f"docling status={result.status.value}: {details}")

    doc = result.document
    pages = {page_no: ParsedPage(page_no=page_no) for page_no in sorted(doc.pages)}
    for item, _depth in doc.iterate_items():
        prov = getattr(item, "prov", None)
        if not prov:
            continue
        level = None
        if isinstance(item, TableItem):
            kind, text = "table", item.export_to_markdown(doc)
        elif isinstance(item, TitleItem):
            kind, text, level = "heading", item.text, 0
        elif isinstance(item, SectionHeaderItem):
            kind, text, level = "heading", item.text, item.level
        elif isinstance(item, ListItem):
            kind, text = "list_item", item.text
        elif isinstance(item, TextItem):
            kind, text = "text", item.text
        else:
            continue  # pictures, forms etc. carry no text we can cite
        if not text.strip():
            continue
        page_start, page_end = prov[0].page_no, prov[-1].page_no
        pages.setdefault(page_start, ParsedPage(page_no=page_start)).blocks.append(
            Block(kind=kind, text=text.strip(), page_no=page_start, page_end=page_end, level=level)
        )
    return [pages[n] for n in sorted(pages)]


# ---------------------------------------------------------------- PyMuPDF


def parse_with_pymupdf(path: Path, ocr: bool, timeout_s: float) -> list[ParsedPage]:
    # PyMuPDF has no OCR here; OCR documents rely on Docling. Timeout is not applicable.
    pages: list[ParsedPage] = []
    with pymupdf.open(path) as pdf:
        for index, page in enumerate(pdf):
            page_no = index + 1
            tables = page.find_tables().tables
            table_rects = [pymupdf.Rect(t.bbox) for t in tables]
            positioned: list[tuple[float, Block]] = [
                (
                    t.bbox[1],
                    Block(
                        kind="table",
                        text=t.to_markdown().strip(),
                        page_no=page_no,
                        page_end=page_no,
                    ),
                )
                for t in tables
            ]
            for x0, y0, x1, y1, text, _no, block_type in page.get_text("blocks"):
                if block_type != 0 or not text.strip():
                    continue  # image block or empty
                if any(pymupdf.Rect(x0, y0, x1, y1).intersects(r) for r in table_rects):
                    continue  # already captured as part of a table
                positioned.append(
                    (y0, Block(kind="text", text=text.strip(), page_no=page_no, page_end=page_no))
                )
            positioned.sort(key=lambda pair: pair[0])
            pages.append(ParsedPage(page_no=page_no, blocks=[b for _, b in positioned]))
    return pages


DEFAULT_PARSERS: Sequence[PageParser] = (
    ("docling", parse_with_docling),
    ("pymupdf", parse_with_pymupdf),
)


# ---------------------------------------------------------------- entry point


def pdf_info(path: Path) -> tuple[int, dict[str, str]]:
    """Page count and non-empty PDF metadata (title, creationDate, modDate, ...)."""
    with pymupdf.open(path) as pdf:
        metadata = {k: str(v) for k, v in (pdf.metadata or {}).items() if v}
        return pdf.page_count, metadata


def parse_pdf(
    path: Path,
    doc_id: str,
    ocr: bool,
    timeout_s: float,
    parsers: Sequence[PageParser] = DEFAULT_PARSERS,
) -> ParseOutcome:
    try:
        page_count, metadata = pdf_info(path)
    except Exception as exc:  # corrupt / encrypted / not a PDF
        return ParseOutcome(
            doc_id=doc_id,
            document=None,
            pdf_page_count=None,
            errors=[f"cannot open PDF: {type(exc).__name__}: {exc}"],
        )

    errors: list[str] = []
    for name, parse in parsers:
        try:
            pages = parse(path, ocr, timeout_s)
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
            continue
        document = ParsedDocument(
            doc_id=doc_id,
            parser=name,
            pdf_page_count=page_count,
            pages=pages,
            pdf_metadata=metadata,
        )
        return ParseOutcome(
            doc_id=doc_id, document=document, pdf_page_count=page_count, errors=errors
        )

    return ParseOutcome(doc_id=doc_id, document=None, pdf_page_count=page_count, errors=errors)
