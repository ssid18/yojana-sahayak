"""Load and validate the human-curated source list (`data/sources.csv`, context.md §7)."""

import csv
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

SchemeId = Literal["pm_kisan", "pm_jay", "pmay_g", "pmay_u"]
# Display names used in chunk context headers.
SCHEME_NAMES: dict[str, str] = {
    "pm_kisan": "PM-KISAN",
    "pm_jay": "Ayushman Bharat PM-JAY",
    "pmay_g": "PMAY-G (Pradhan Mantri Awaas Yojana - Gramin)",
    "pmay_u": "PMAY-U 2.0 (Pradhan Mantri Awas Yojana - Urban 2.0)",
}
DocType = Literal["guideline", "faq", "supplementary"]
# approved: may be indexed once its parse/gate results are reviewed.
# hold: downloaded and parsed for review only; never indexed until changed to approved.
SourceStatus = Literal["approved", "hold"]


class SourceRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str = Field(pattern=r"^[a-z0-9_]+$")
    scheme_id: SchemeId
    document_title: str = Field(min_length=1)
    source_url: str
    doc_type: DocType
    expect_tables: bool
    ocr: bool = False
    status: SourceStatus
    notes: str = ""
    # User-facing notice appended to answers that cite this document (shown once per
    # document, only when cited). Owner-written data, never LLM output.
    staleness_notice: str = ""

    @field_validator("source_url")
    @classmethod
    def _https_only(cls, value: str) -> str:
        if not value.startswith("https://"):
            raise ValueError("source_url must be an https:// URL")
        return value

    def raw_path(self, raw_dir: Path) -> Path:
        return raw_dir / self.scheme_id / f"{self.doc_id}.pdf"


COLUMNS = list(SourceRecord.model_fields)


class SourcesError(ValueError):
    """sources.csv is malformed. The message lists every problem found."""


def _clean_row(row: dict[str, str]) -> dict[str, str]:
    cleaned = {k.strip(): (v or "").strip() for k, v in row.items()}
    # An empty `ocr` cell means the documented default (false).
    if cleaned.get("ocr") == "":
        cleaned.pop("ocr")
    return cleaned


def load_sources(path: Path) -> list[SourceRecord]:
    if not path.exists():
        raise SourcesError(f"{path} not found")

    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = [h.strip() for h in (reader.fieldnames or [])]
        if set(header) != set(COLUMNS):
            missing = sorted(set(COLUMNS) - set(header))
            extra = sorted(set(header) - set(COLUMNS))
            raise SourcesError(f"{path}: wrong columns (missing={missing}, unexpected={extra})")
        rows = list(reader)

    records: list[SourceRecord] = []
    errors: list[str] = []
    for line_no, row in enumerate(rows, start=2):  # line 1 is the header
        try:
            records.append(SourceRecord(**_clean_row(row)))
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()
            )
            errors.append(f"line {line_no}: {problems}")

    seen: set[str] = set()
    for record in records:
        if record.doc_id in seen:
            errors.append(f"duplicate doc_id: {record.doc_id}")
        seen.add(record.doc_id)

    if errors:
        raise SourcesError(f"{path}:\n  " + "\n  ".join(errors))
    return records
