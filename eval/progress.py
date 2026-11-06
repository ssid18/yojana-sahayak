"""Keep third-party progress bars (BGE-M3 / FlagEmbedding) out of tool output."""

import io
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stderr

PROGRESS_BAR = re.compile(r"\d+%\|.*\|\s*\d+/\d+")


@contextmanager
def quiet_progress_bars() -> Iterator[None]:
    """Drop third-party progress bars from stderr (they print rates and bar characters);
    any other stderr text, such as warnings, is passed through."""
    buffer = io.StringIO()
    try:
        with redirect_stderr(buffer):
            yield
    finally:
        lines = re.split(r"[\r\n]+", buffer.getvalue())
        kept = [line for line in lines if line.strip() and not PROGRESS_BAR.search(line)]
        if kept:
            print("\n".join(kept), file=sys.stderr)
