"""Last-line redaction for everything the eval runner writes or prints.

Provider error text is never kept in the first place (eval.pacing keeps only allow-listed
fields from it). This pass masks identifier- and key-like strings in every run file,
summary, log line and console message, in case any reaches them by another route:
organisation / project / account ids, API keys, bearer tokens and credential assignments.
Hex digests (chunk ids, sha256 values, revisions) and run ids are not affected.

Inside URLs (source links in citations) the generic long-token rule does not apply, so a
document filename such as "PMAYU2OperationalGuidelinesFinalVersion2024Rev3.pdf" stays
intact; the named id, key and credential rules still do. `redact_counts` also returns how
many masks each rule applied (counts only, never the values).
"""

import re

REDACTED = "[REDACTED]"
REDACTED_ID = "[REDACTED-ID]"
REDACTED_KEY = "[REDACTED-KEY]"
LONG_TOKEN = "long_token"

# (name, pattern, replacement), applied in this order
RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("bearer_token", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+"), f"Bearer {REDACTED}"),
    (
        "credential",
        # an opening quote (escaped, inside JSON text) is kept; the value stops at any
        # quote or backslash, so JSON text stays valid
        re.compile(
            r"(?i)\b(authorization|x-api-key|api[_-]?key|password)(\s*[:=]\s*)(\\?[\"']?)"
            r"[^\s,;\"'`\\]+"
        ),
        rf"\1\2\3{REDACTED}",
    ),
    ("groq_key", re.compile(r"\bgsk_[A-Za-z0-9_]{8,}"), REDACTED_KEY),
    ("sk_key", re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"), REDACTED_KEY),
    # org_..., proj_..., project_..., acct_..., account_..., user_... ids (with a digit)
    (
        "account_id",
        re.compile(
            r"(?i)\b(?:org|proj|project|acct|account|user)_(?=[A-Za-z0-9]*[0-9])[A-Za-z0-9]{6,}"
        ),
        REDACTED_ID,
    ),
    # long mixed-case letter+digit tokens look like keys; lowercase hex digests do not
    (
        LONG_TOKEN,
        re.compile(
            r"\b(?=[A-Za-z0-9]*[a-z])(?=[A-Za-z0-9]*[A-Z])(?=[A-Za-z0-9]*[0-9])[A-Za-z0-9]{32,}\b"
        ),
        REDACTED_KEY,
    ),
]
RULE_NAMES = [name for name, _, _ in RULES]
# A URL ends at whitespace, a quote, a backslash (JSON escapes) or angle brackets.
_URL = re.compile(r"https?://[^\s\"'<>\\`]+")


def _apply(text: str, counts: dict[str, int], *, in_url: bool) -> str:
    for name, pattern, replacement in RULES:
        if in_url and name == LONG_TOKEN:
            continue
        text, n = pattern.subn(replacement, text)
        counts[name] += n
    return text


def redact_counts(text: str) -> tuple[str, dict[str, int]]:
    """(masked text, masks applied per rule name)."""
    counts = dict.fromkeys(RULE_NAMES, 0)
    out, last = [], 0
    for url in _URL.finditer(text):
        out.append(_apply(text[last : url.start()], counts, in_url=False))
        out.append(_apply(url.group(0), counts, in_url=True))
        last = url.end()
    out.append(_apply(text[last:], counts, in_url=False))
    return "".join(out), counts


def redact(text: str) -> str:
    return redact_counts(text)[0]
