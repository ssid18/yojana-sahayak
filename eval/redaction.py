"""Last-line redaction for everything the eval runner writes or prints.

Provider error text is never kept in the first place (eval.pacing keeps only allow-listed
fields from it). This pass masks identifier- and key-like strings in every run file,
summary, log line and console message, in case any reaches them by another route:
organisation / project / account ids, API keys, bearer tokens and credential assignments.
Hex digests (chunk ids, sha256 values, revisions) and run ids are not affected.
"""

import re

REDACTED = "[REDACTED]"
REDACTED_ID = "[REDACTED-ID]"
REDACTED_KEY = "[REDACTED-KEY]"

_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+"), f"Bearer {REDACTED}"),
    (
        # an opening quote (escaped, inside JSON text) is kept; the value stops at any
        # quote or backslash, so JSON text stays valid
        re.compile(
            r"(?i)\b(authorization|x-api-key|api[_-]?key|password)(\s*[:=]\s*)(\\?[\"']?)"
            r"[^\s,;\"'`\\]+"
        ),
        rf"\1\2\3{REDACTED}",
    ),
    (re.compile(r"\bgsk_[A-Za-z0-9_]{8,}"), REDACTED_KEY),  # Groq keys
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"), REDACTED_KEY),
    # org_..., proj_..., project_..., acct_..., account_..., user_... ids (with a digit)
    (
        re.compile(
            r"(?i)\b(?:org|proj|project|acct|account|user)_(?=[A-Za-z0-9]*[0-9])[A-Za-z0-9]{6,}"
        ),
        REDACTED_ID,
    ),
    # long mixed-case letter+digit tokens look like keys; lowercase hex digests do not
    (
        re.compile(
            r"\b(?=[A-Za-z0-9]*[a-z])(?=[A-Za-z0-9]*[A-Z])(?=[A-Za-z0-9]*[0-9])[A-Za-z0-9]{32,}\b"
        ),
        REDACTED_KEY,
    ),
]


def redact(text: str) -> str:
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text
