"""Section-aware chunking (context.md §7, D8).

Rules:
- A chunk never crosses a heading. Consecutive headings form one section path
  ("A > B"); a heading with no text under it never becomes a chunk on its own. A
  "heading" over `heading_max_tokens` (a mis-detected paragraph) still starts a new
  section, labelled with its first words, and its full text is kept as prose.
- Prose blocks are packed up to `max_tokens` body tokens; a block longer than that is
  split at sentence boundaries, then word boundaries. No overlap.
- Tables are separate chunks. Docling's alignment padding is collapsed first. A table
  keeps its caption / immediately preceding intro line. An oversized table is split
  between rows only, repeating the header row (and the intro) in every piece; a single
  row larger than the budget is kept whole and flagged.
- Tiny sibling sections are merged: consecutive sections whose body is under
  `tiny_section_tokens` and whose headings are siblings (same numbering family and
  depth, e.g. "Step 3:" / "Step 4:", under the same parent heading) are combined up to
  the token budget. Their headings move into the body; the label becomes a range
  ("Step 3 – Step 7"). Docling assigns every heading the same level, so siblings are
  inferred from heading numbering; un-numbered headings are never merged.
- Parent stubs fold into the first child's label: an annexure section whose whole body
  is a short cross-reference ("Annexure-3" / "(Para 4.4 of the Guidelines)") followed
  by its first child section becomes part of that child's label ("Annexure-3 (Para 4.4
  of the Guidelines) > <child>"). The child's body is unchanged.
- Lists stay whole: a paragraph ending in ':' and the 2+ list items after it may finish
  up to `list_overflow_ratio` over the budget (400 -> 440) to stay in one chunk. If that
  is not enough, a new chunk starts before the lead-in; if the lead-in plus list still
  exceeds the ceiling, it is split only between complete items. Every chunk over the
  budget records an `overflow_reason`.
- Year ranges whose dash was lost in extraction ("20242029") are restored to
  "2024–2029" (two plausible years, second later than first). Every replacement is
  reported.
- chunk_id = sha256(doc_id|version|chunker_version|chunk_index)[:16].
  Increment CHUNKER_VERSION whenever these rules change.
"""

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel

from app.config import Settings
from ingestion.parse import Block, ParsedDocument
from ingestion.sources import SCHEME_NAMES, SourceRecord

CHUNKER_VERSION = 1

TokenCounter = Callable[[str], int]
_SEPARATOR_ROW = re.compile(r"^\|[\s:|-]+\|$")
_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")
NO_SECTION = "(none)"


class ChunkSettings(BaseModel):
    max_tokens: int
    table_intro_max_tokens: int
    heading_max_tokens: int
    tiny_section_tokens: int = 50
    list_overflow_ratio: float = 0.10

    @property
    def list_max_tokens(self) -> int:
        """Hard ceiling for a chunk holding a list kept whole with its lead-in."""
        return int(self.max_tokens * (1 + self.list_overflow_ratio))

    @classmethod
    def from_settings(cls, s: Settings) -> "ChunkSettings":
        return cls(
            max_tokens=s.chunk_max_tokens,
            table_intro_max_tokens=s.table_intro_max_tokens,
            heading_max_tokens=s.heading_max_tokens,
            tiny_section_tokens=s.tiny_section_tokens,
            list_overflow_ratio=s.list_overflow_ratio,
        )


# ---------------------------------------------------------------- year ranges

# Two years run together because the dash was lost, e.g. "(20242029)". Not part of a
# longer number/identifier (no adjacent word chars, '-', '/', '.').
_YEAR_PAIR = re.compile(r"(?<![\w/.-])((?:19|20)\d{2})((?:19|20)\d{2})(?![\w/-]|\.\d)")


class Normalization(BaseModel):
    doc_id: str
    page_no: int
    original: str
    replacement: str
    context: str


def _normalize_years(text: str) -> tuple[str, list[tuple[str, str, str]]]:
    changes: list[tuple[str, str, str]] = []

    def replace(m: re.Match) -> str:
        first, second = m.group(1), m.group(2)
        if int(second) <= int(first):
            return m.group(0)
        new = f"{first}–{second}"
        context = text[max(0, m.start() - 40) : m.end() + 20].replace("\n", " ")
        changes.append((m.group(0), new, context))
        return new

    return _YEAR_PAIR.sub(replace, text), changes


def normalize_document(doc: ParsedDocument) -> tuple[ParsedDocument, list[Normalization]]:
    """Copy of `doc` with lost year-range dashes restored, plus a log of every change."""
    log: list[Normalization] = []
    normalized = doc.model_copy(deep=True)
    for page in normalized.pages:
        for block in page.blocks:
            new_text, changes = _normalize_years(block.text)
            block.text = new_text
            log.extend(
                Normalization(
                    doc_id=doc.doc_id, page_no=block.page_no, original=o, replacement=r, context=c
                )
                for o, r, c in changes
            )
    return normalized, log


# ---------------------------------------------------------------- heading siblings

_HEADING_FAMILIES = (
    ("step", re.compile(r"(?i)^step\s*\d+\b")),
    ("annexure", re.compile(r"(?i)^annexure[\s\-–]*[0-9ivx]+[a-z]?\b")),
    ("alpha", re.compile(r"^[A-Z][.)]\s")),
    ("roman", re.compile(r"(?i)^\(?(?:i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii)\)\s")),
)
_NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)[.)]?\s")


def heading_class(text: str) -> tuple[str, int] | None:
    """(family, depth) from a heading's numbering, or None for un-numbered headings."""
    text = text.strip() + " "
    for family, pattern in _HEADING_FAMILIES:
        if pattern.match(text):
            return family, 1
    m = _NUMBERED.match(text)
    if m:
        return "num", m.group(1).count(".") + 1
    return None


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    scheme_id: str
    document_title: str
    doc_type: str
    source_url: str
    version: int
    chunker_version: int
    chunk_index: int
    section: str
    page_start: int
    page_end: int
    content_type: Literal["text", "table"]
    context_header: str
    text: str  # body only; the header is stored separately
    token_count: int  # body tokens
    table_part: str | None = None  # e.g. "2/3" for a split table
    oversized_row: bool = False
    merged_sections: int = 1  # >1 when tiny sibling sections were combined
    overflow_reason: str | None = None  # set when a list was allowed past max_tokens
    folded_parent: str | None = None  # parent stub folded into this section's label

    def embedding_text(self) -> str:
        return f"{self.context_header}\n\n{self.text}"


def make_chunk_id(doc_id: str, version: int, chunker_version: int, chunk_index: int) -> str:
    key = f"{doc_id}|{version}|{chunker_version}|{chunk_index}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def compact_table(markdown: str) -> str:
    """Collapse Docling's cell padding; keeps every cell and row."""
    markdown = re.sub(r"[ \t]{2,}", " ", markdown)
    return re.sub(r"-{3,}", "---", markdown)


# ---------------------------------------------------------------- builder


@dataclass
class _Piece:
    kind: Literal["text", "table"]
    section: str
    text: str
    page_start: int
    page_end: int
    tokens: int
    table_part: str | None = None
    oversized_row: bool = False
    section_id: int = 0
    sibling_key: tuple | None = None  # (family, depth, parent heading index) or None
    heading_texts: list[str] = field(default_factory=list)
    merged_sections: int = 1
    overflow_reason: str | None = None
    folded_parent: str | None = None


# A paragraph ending in ':' introduces the list items that follow it.
_LEAD_IN = re.compile(r":\s*[-–]?\s*$")

Unit = tuple[str, int, int, str]  # (text, page_start, page_end, joiner before it)


@dataclass
class _Builder:
    count: TokenCounter
    cfg: ChunkSettings
    path: list[Block] = field(default_factory=list)  # heading blocks of the current section
    label: str | None = None  # section label for an over-long heading
    last_was_heading: bool = False
    pending: list[Block] = field(default_factory=list)
    pieces: list[_Piece] = field(default_factory=list)
    section_id: int = 0
    sibling_key: tuple | None = None
    heading_log: list[tuple[str, int] | None] = field(default_factory=list)

    @property
    def section(self) -> str:
        if self.label is not None:
            return self.label
        return " > ".join(b.text for b in self.path) or NO_SECTION

    def _meta(self) -> dict:
        return {
            "section_id": self.section_id,
            "sibling_key": self.sibling_key,
            "heading_texts": [b.text for b in self.path],
        }

    def _log_heading(self, text: str) -> tuple | None:
        """Record a heading; return its sibling key (family, depth, parent index)."""
        cls = heading_class(text)
        key = None
        if cls is not None:
            family, depth = cls
            parent = -1
            for idx in range(len(self.heading_log) - 1, -1, -1):
                other = self.heading_log[idx]
                if other is None or other[0] != family or other[1] < depth:
                    parent = idx
                    break
            key = (family, depth, parent)
        self.heading_log.append(cls)
        return key

    # -- headings

    def heading(self, block: Block) -> None:
        self.flush_prose()
        if not self.last_was_heading:
            self.path, self.label = [], None
            self.section_id += 1
        self.path = [*self.path, block]  # no cap: never drop a heading
        self.sibling_key = self._log_heading(block.text)  # the last heading decides
        self.last_was_heading = True

    def keep_orphan_headings(self) -> None:
        """Headings that never reached a chunk (followed by an over-long heading, or at the
        end of the document) are kept as prose so their text is not lost."""
        if self.last_was_heading and self.path:
            first, last = self.path[0], self.path[-1]
            self.pending.append(
                Block(
                    kind="text",
                    text="\n".join(b.text for b in self.path),
                    page_no=first.page_no,
                    page_end=last.page_end,
                )
            )
            self.sibling_key = None  # its body is the headings themselves: never merged
            self.last_was_heading = False

    def long_heading(self, block: Block) -> None:
        """A 'heading' over the token limit: still starts a new section (so the previous
        section label does not run on), labelled with its first words; the full text is
        kept as prose."""
        self.keep_orphan_headings()
        self.flush_prose()
        words = block.text.split()
        self.path = []
        self.label = " ".join(words[:12]) + (" …" if len(words) > 12 else "")
        self.section_id += 1
        self._log_heading(block.text)
        self.sibling_key = None
        self.pending.append(block)
        self.last_was_heading = False

    # -- prose

    def prose(self, block: Block) -> None:
        self.pending.append(block)
        self.last_was_heading = False

    def _split_long(self, text: str) -> list[str]:
        """Split text over budget at sentence, then word, boundaries."""
        units: list[str] = []
        for sentence in _SENTENCE_END.split(text):
            if self.count(sentence) <= self.cfg.max_tokens:
                units.append(sentence)
                continue
            current: list[str] = []
            for word in sentence.split():
                if current and self.count(" ".join([*current, word])) > self.cfg.max_tokens:
                    units.append(" ".join(current))
                    current = []
                current.append(word)
            if current:
                units.append(" ".join(current))
        return units

    def _units(self, block: Block) -> list[Unit]:
        """A block as one unit, or as sentence/word parts when it is over budget."""
        if self.count(block.text) <= self.cfg.max_tokens:
            return [(block.text, block.page_no, block.page_end, "\n")]
        return [
            (part, block.page_no, block.page_end, "\n" if i == 0 else " ")
            for i, part in enumerate(self._split_long(block.text))
        ]

    def _segments(self, blocks: list[Block]) -> list[list[Block]]:
        """Group blocks: a lead-in paragraph ending in ':' plus the 2+ list items right
        after it form one list segment; every other block is its own segment."""
        segments: list[list[Block]] = []
        i = 0
        while i < len(blocks):
            j = i + 1
            if (
                _LEAD_IN.search(blocks[i].text)
                and self.count(blocks[i].text) <= self.cfg.max_tokens
            ):
                while j < len(blocks) and blocks[j].kind == "list_item":
                    j += 1
                if j - i - 1 >= 2:
                    segments.append(blocks[i:j])
                    i = j
                    continue
            segments.append([blocks[i]])
            i += 1
        return segments

    def flush_prose(self) -> None:
        """Pack pending prose into chunks of at most max_tokens. A list with its lead-in
        may run to list_max_tokens so it stays in one chunk (see context.md §7)."""
        if not self.pending:
            return
        segments = self._segments(self.pending)
        self.pending = []
        budget, ceiling = self.cfg.max_tokens, self.cfg.list_max_tokens
        current: list[Unit] = []

        def render(items: list[Unit]) -> str:
            text = items[0][0]
            for unit_text, _, _, joiner in items[1:]:
                text += joiner + unit_text
            return text

        def size(items: list[Unit]) -> int:
            return self.count(render(items))

        def emit(reason: str | None = None) -> None:
            text = render(current)
            tokens = self.count(text)
            self.pieces.append(
                _Piece(
                    kind="text",
                    section=self.section,
                    text=text,
                    page_start=min(u[1] for u in current),
                    page_end=max(u[2] for u in current),
                    tokens=tokens,
                    overflow_reason=reason if tokens > budget else None,
                    **self._meta(),
                )
            )
            current.clear()

        def add(unit: Unit) -> None:
            if current and size([*current, unit]) > budget:
                emit()
            current.append(unit)

        for segment in segments:
            if len(segment) == 1:
                for unit in self._units(segment[0]):
                    add(unit)
                continue

            items = len(segment) - 1
            group = [u for block in segment for u in self._units(block)]
            whole = f"list of {items} items kept whole with its lead-in"
            if size([*current, *group]) <= budget:
                current.extend(group)
                continue
            if current and size([*current, *group]) <= ceiling:
                current.extend(group)  # the list finishes slightly over budget
                emit(whole)
                continue
            if current:
                emit()  # start a new chunk before the list
            if size(group) <= ceiling:
                current.extend(group)
                if size(current) > budget:
                    emit(whole)
                continue

            # Too long even with the tolerance: split between complete items only. The
            # lead-in stays with the first item (allowed up to the ceiling).
            current.extend(self._units(segment[0]))
            for n, block in enumerate(segment[1:]):
                units = self._units(block)
                if len(units) > 1:  # an item over budget on its own: sentence split
                    for unit in units:
                        add(unit)
                    continue
                if n == 0 and budget < size([*current, *units]) <= ceiling:
                    current.extend(units)
                    emit("lead-in kept with the first item of a long list")
                    continue
                add(units[0])
        if current:
            emit()

    # -- tables

    def _take_intro(self) -> tuple[str | None, int | None]:
        """Caption / intro line for the next table: the last pending prose block if short
        (moved into the table chunk), else its last sentence if short (copied)."""
        if not self.pending:
            return None, None
        last = self.pending[-1]
        if self.count(last.text) <= self.cfg.table_intro_max_tokens:
            self.pending.pop()
            return last.text, last.page_no
        tail = _SENTENCE_END.split(last.text)[-1]
        if self.count(tail) <= self.cfg.table_intro_max_tokens:
            return tail, last.page_end
        return None, None

    def table(self, block: Block) -> None:
        intro, intro_page = self._take_intro()
        self.flush_prose()
        self.last_was_heading = False

        lines = [line.strip() for line in compact_table(block.text).splitlines() if line.strip()]
        n_header = 2 if len(lines) > 1 and _SEPARATOR_ROW.match(lines[1]) else 1
        header, rows = lines[:n_header], lines[n_header:]
        prefix = f"{intro}\n\n" if intro else ""
        page_start = min(block.page_no, intro_page or block.page_no)

        def render(body_rows: list[str]) -> str:
            return prefix + "\n".join(header + body_rows)

        def piece(body_rows: list[str], oversized: bool = False) -> _Piece:
            text = render(body_rows)
            return _Piece(
                kind="table",
                section=self.section,
                text=text,
                page_start=page_start,
                page_end=block.page_end,
                tokens=self.count(text),
                oversized_row=oversized,
                **self._meta(),
            )

        if self.count(render(rows)) <= self.cfg.max_tokens:
            self.pieces.append(piece(rows))
            return

        parts: list[_Piece] = []
        current: list[str] = []
        for row in rows:
            if self.count(render([*current, row])) <= self.cfg.max_tokens:
                current.append(row)
                continue
            if current:
                parts.append(piece(current))
                current = []
            if self.count(render([row])) > self.cfg.max_tokens:
                parts.append(piece([row], oversized=True))  # never split a row
            else:
                current = [row]
        if current:
            parts.append(piece(current))
        for i, part in enumerate(parts, start=1):
            part.table_part = f"{i}/{len(parts)}"
        self.pieces.extend(parts)


# ---------------------------------------------------------------- sections


def _sections(pieces: list[_Piece]) -> list[list[_Piece]]:
    sections: list[list[_Piece]] = []
    for p in pieces:
        if sections and sections[-1][0].section_id == p.section_id:
            sections[-1].append(p)
        else:
            sections.append([p])
    return sections


# ---------------------------------------------------------------- parent-stub fold

_STUB_FAMILIES = ("annexure",)  # container headings whose stub folds into the first child


def fold_parent_stubs(pieces: list[_Piece], cfg: ChunkSettings) -> list[_Piece]:
    """A container section (e.g. "Annexure-3") whose whole body is one short text piece
    (e.g. "(Para 4.4 of the Guidelines)") followed directly by its first child section
    (an un-numbered or differently numbered heading, not another annexure) is folded into
    that child's label: "Annexure-3 (Para 4.4 of the Guidelines) > <child label>". The
    stub text moves to the label/context header, so the child's body and tables are
    untouched and the stub is no longer a chunk of its own."""
    sections = _sections(pieces)
    out: list[_Piece] = []
    i = 0
    while i < len(sections):
        section = sections[i]
        stub = section[0]
        cls = heading_class(stub.heading_texts[-1]) if stub.heading_texts else None
        nxt = sections[i + 1] if i + 1 < len(sections) else None
        child_cls = (
            heading_class(nxt[0].heading_texts[-1]) if nxt and nxt[0].heading_texts else None
        )
        if (
            nxt is not None
            and len(section) == 1
            and stub.kind == "text"
            and stub.tokens < cfg.tiny_section_tokens
            and cls is not None
            and cls[0] in _STUB_FAMILIES
            and (child_cls is None or child_cls[0] != cls[0])
        ):
            note = f"{stub.section} {' '.join(stub.text.split())}"
            for p in nxt:
                p.section = f"{note} > {p.section}"
                p.folded_parent = note  # pages stay the body's own pages
            out.extend(nxt)
            i += 2
            continue
        out.extend(section)
        i += 1
    return out


# ---------------------------------------------------------------- tiny-section merge


def _range_label(piece: _Piece) -> str:
    return piece.heading_texts[-1].strip().rstrip(":").strip()


def merge_tiny_siblings(
    pieces: list[_Piece], count: TokenCounter, cfg: ChunkSettings
) -> list[_Piece]:
    """Combine consecutive tiny sibling sections (see module docstring). Sections that
    are large, tables, un-numbered or split into several pieces are left alone."""
    sections = _sections(pieces)

    def is_tiny(section: list[_Piece]) -> bool:
        p = section[0]
        return (
            len(section) == 1
            and p.kind == "text"
            and p.sibling_key is not None
            and p.tokens < cfg.tiny_section_tokens
        )

    def body(group: list[_Piece]) -> str:
        return "\n".join("\n".join([*p.heading_texts, p.text]) for p in group)

    out: list[_Piece] = []
    group: list[_Piece] = []

    def flush() -> None:
        if len(group) == 1:
            out.append(group[0])
        elif group:
            text = body(group)
            out.append(
                _Piece(
                    kind="text",
                    section=f"{_range_label(group[0])} – {_range_label(group[-1])}",
                    text=text,
                    page_start=min(p.page_start for p in group),
                    page_end=max(p.page_end for p in group),
                    tokens=count(text),
                    section_id=group[0].section_id,
                    merged_sections=len(group),
                )
            )
        group.clear()

    for section in sections:
        if is_tiny(section):
            p = section[0]
            if (
                group
                and p.sibling_key == group[-1].sibling_key
                and count(body([*group, p])) <= cfg.max_tokens
            ):
                group.append(p)
                continue
            flush()
            group.append(p)
            continue
        flush()
        out.extend(section)
    flush()
    return out


# ---------------------------------------------------------------- entry point


def context_header(source: SourceRecord, section: str) -> str:
    scheme = SCHEME_NAMES.get(source.scheme_id, source.scheme_id)
    return f"Scheme: {scheme} | Document: {source.document_title} | Section: {section}"


def chunk_document(
    doc: ParsedDocument,
    source: SourceRecord,
    version: int,
    count: TokenCounter,
    cfg: ChunkSettings,
) -> list[Chunk]:
    doc, _ = normalize_document(doc)
    builder = _Builder(count=count, cfg=cfg)
    for page in doc.pages:
        for block in page.blocks:
            if block.kind == "heading":
                if count(block.text) <= cfg.heading_max_tokens:
                    builder.heading(block)
                else:
                    builder.long_heading(block)
            elif block.kind == "table":
                builder.table(block)
            else:  # text and list items
                builder.prose(block)
    builder.keep_orphan_headings()
    builder.flush_prose()
    pieces = fold_parent_stubs(builder.pieces, cfg)
    pieces = merge_tiny_siblings(pieces, count, cfg)

    return [
        Chunk(
            chunk_id=make_chunk_id(source.doc_id, version, CHUNKER_VERSION, index),
            doc_id=source.doc_id,
            scheme_id=source.scheme_id,
            document_title=source.document_title,
            doc_type=source.doc_type,
            source_url=source.source_url,
            version=version,
            chunker_version=CHUNKER_VERSION,
            chunk_index=index,
            section=p.section,
            page_start=p.page_start,
            page_end=p.page_end,
            content_type=p.kind,
            context_header=context_header(source, p.section),
            text=p.text,
            token_count=p.tokens,
            table_part=p.table_part,
            oversized_row=p.oversized_row,
            merged_sections=p.merged_sections,
            overflow_reason=p.overflow_reason,
            folded_parent=p.folded_parent,
        )
        for index, p in enumerate(pieces)
    ]


# ---------------------------------------------------------------- validation


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def validate_chunks(
    doc: ParsedDocument,
    source: SourceRecord,
    chunks: list[Chunk],
    count: TokenCounter,
    cfg: ChunkSettings,
) -> list[str]:
    """Problems found; empty means the chunks are complete and well-formed."""
    doc, _ = normalize_document(doc)  # chunks are built from the normalized text
    problems: list[str] = []
    bodies = _squash("".join(c.text for c in chunks))
    headers = _squash(" ".join(c.context_header for c in chunks))
    folded = _squash(" ".join(c.folded_parent for c in chunks if c.folded_parent))

    for page in doc.pages:
        for block in page.blocks:
            if block.kind == "table":
                rows = [r.strip() for r in compact_table(block.text).splitlines() if r.strip()]
                missing = [r for r in rows if _squash(r) not in bodies]
                if missing:
                    problems.append(f"p.{block.page_no}: {len(missing)} table row(s) missing")
            elif block.kind == "heading" and count(block.text) <= cfg.heading_max_tokens:
                if _squash(block.text) not in headers and _squash(block.text) not in bodies:
                    problems.append(f"p.{block.page_no}: heading missing: {block.text[:60]!r}")
            elif _squash(block.text) not in bodies and _squash(block.text) not in folded:
                problems.append(f"p.{block.page_no}: text missing: {block.text[:60]!r}")

    for c in chunks:
        if c.scheme_id != source.scheme_id or c.doc_id != source.doc_id:
            problems.append(f"chunk {c.chunk_index}: wrong scheme/doc")
        if c.folded_parent and _squash(c.folded_parent) not in _squash(c.context_header):
            problems.append(f"chunk {c.chunk_index}: folded parent missing from its header")
        allowed = cfg.list_max_tokens if c.overflow_reason else cfg.max_tokens
        if c.token_count > allowed and not c.oversized_row:
            problems.append(f"chunk {c.chunk_index}: {c.token_count} tokens over budget")
        if c.content_type == "table":
            table_lines = [ln for ln in c.text.split("\n\n")[-1].splitlines() if ln.strip()]
            bad = [ln for ln in table_lines if not (ln.startswith("|") and ln.endswith("|"))]
            if bad:
                problems.append(f"chunk {c.chunk_index}: {len(bad)} table line(s) not whole rows")
    # Every piece of a split table starts with the same header row as its first piece.
    first_header: str | None = None
    for c in chunks:
        if c.table_part is None:
            continue
        header_line = c.text.split("\n\n")[-1].splitlines()[0]
        if c.table_part.startswith("1/"):
            first_header = header_line
        elif header_line != first_header:
            problems.append(f"chunk {c.chunk_index}: split table piece without repeated header")

    if len({c.chunk_id for c in chunks}) != len(chunks):
        problems.append("duplicate chunk_ids")
    return problems
