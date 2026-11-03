"""Synthetic test documents. They describe a fictional scheme; no real scheme facts."""

from pathlib import Path

import pymupdf

FILLER = [
    "Test Scheme Alpha is a fictional programme used only in automated tests.",
    "This paragraph exists so that the page has a realistic amount of text on it.",
    "Applicants described here are invented and no rule in this file is real.",
    "The quality gate needs several lines of text per page to consider it complete.",
]

SAMPLE_TABLE = [
    ["Category", "Code", "Remark"],
    ["Alpha", "A-1", "first row"],
    ["Beta", "B-2", "second row"],
    ["Gamma", "C-3", "third row"],
]


def make_pdf(
    path: Path,
    pages: list[list[str]],
    table: list[list[str]] | None = None,
    table_page: int = 0,
) -> Path:
    """Write a PDF with the given lines per page and an optional ruled table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for index, lines in enumerate(pages):
        page = doc.new_page()
        y = 72.0
        for line in lines:
            page.insert_text((72, y), line, fontsize=11)
            y += 16
        if table and index == table_page:
            x0, y0, col_w, row_h = 72.0, y + 24, 150.0, 22.0
            for r, row in enumerate(table):
                for c, cell in enumerate(row):
                    rect = pymupdf.Rect(
                        x0 + c * col_w, y0 + r * row_h, x0 + (c + 1) * col_w, y0 + (r + 1) * row_h
                    )
                    page.draw_rect(rect, color=(0, 0, 0), width=0.8)
                    page.insert_text((rect.x0 + 4, rect.y1 - 7), cell, fontsize=10)
    doc.save(path)
    doc.close()
    return path
