"""eval/HYPOTHESES.md: the pre-registered block is pinned; dated amendments may be added
below it, but the block itself never changes."""

import hashlib
from pathlib import Path

import pytest

HYPOTHESES = Path(__file__).resolve().parents[1] / "eval" / "HYPOTHESES.md"
BEGIN = "<!-- pre-registration: begin -->\n"
END = "\n<!-- pre-registration: end -->\n"
AMENDMENTS = "\n## Amendments\n"
# sha256 of the block as recorded on 2026-11-07 (LF line endings, markers excluded)
BLOCK_SHA256 = "82d2b06295ab2cecb6e43582d2ad3873a1c6f47f0d4208fc0f9a1fdcf0ad7cd1"


def block_sha256(text: str) -> str:
    """Hash of the text between the markers; CRLF counts as LF, so a line-ending rewrite
    on checkout does not change it."""
    text = text.replace("\r\n", "\n")
    assert text.count(BEGIN) == 1 and text.count(END) == 1, "each marker exactly once"
    start, end = text.index(BEGIN) + len(BEGIN), text.index(END)
    assert start < end, "the markers are out of order"
    return hashlib.sha256(text[start:end].encode("utf-8")).hexdigest()


def test_the_pre_registered_block_is_unchanged() -> None:
    assert block_sha256(HYPOTHESES.read_text(encoding="utf-8")) == BLOCK_SHA256


def test_the_block_has_all_six_hypotheses_and_amendments_follow_it() -> None:
    text = HYPOTHESES.read_text(encoding="utf-8").replace("\r\n", "\n")
    block = text[text.index(BEGIN) : text.index(END)]
    for row in ("H1", "H2a", "H2b", "H3", "H4", "H5", "H6"):
        assert f"\n| {row} |" in block
    assert text.index(AMENDMENTS) > text.index(END)


def test_an_appended_amendment_keeps_the_pin(tmp_path: Path) -> None:
    text = HYPOTHESES.read_text(encoding="utf-8")
    amended = text + "\n### 2099-01-01: a later note (between judge runs)\n\nText.\n"
    assert block_sha256(amended) == BLOCK_SHA256
    assert block_sha256(amended.replace("\n", "\r\n")) == BLOCK_SHA256  # CRLF checkout


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("n = 10: directional only", "n = 10: directional"),  # wording
        ("d001, d002, d004", "d001, d002"),  # scope
        ("(>= 1,639 tokens)", "(>= 1,700 tokens)"),  # threshold
    ],
)
def test_any_edit_inside_the_block_breaks_the_pin(old: str, new: str) -> None:
    text = HYPOTHESES.read_text(encoding="utf-8")
    assert text.count(old) == 1
    assert block_sha256(text.replace(old, new)) != BLOCK_SHA256
