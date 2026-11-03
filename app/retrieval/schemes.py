"""Scheme names in questions and answer labels (deterministic, no LLM).

- `detect_schemes(text)` returns the scheme_ids a question names explicitly. Matching
  ignores case and treats spaces, hyphens and dots alike. "PMAY" / "Awas Yojana" without
  Gramin/Urban names both housing schemes. Generic words ("housing", "rural") never count.
- `SCHEME_LABELS` are the canonical answer labels ("PMAY-G: ..."); `leading_label(text)`
  reads a label the model put at the start of a sentence ("PMAY-U 2.0: ...").
"""

import re

SCHEME_LABELS: dict[str, str] = {
    "pm_kisan": "PM-KISAN",
    "pm_jay": "PM-JAY",
    "pmay_g": "PMAY-G",
    "pmay_u": "PMAY-U",
}

_S = r"[\s.\-–]*"  # separator: spaces, dots, hyphens, en dashes (or nothing)
_AWAS = rf"(?:pradhan{_S}mantri{_S})?awaa?s{_S}yojana"
_PATTERNS: dict[str, list[str]] = {
    "pm_kisan": [rf"\bpm{_S}kisan\b", rf"\bkisan{_S}samman{_S}nidhi\b"],
    "pm_jay": [rf"\bpm{_S}jay\b", rf"\bayushman{_S}bharat\b"],
    "pmay_g": [
        rf"\bpmay{_S}(?:g|gramin|rural)\b",
        rf"\b{_AWAS}{_S}(?:g|gramin|rural)\b",
        r"\bawaas\s*(?:\+|plus\b|soft\b)",
    ],
    "pmay_u": [
        rf"\bpmay{_S}(?:u|urban)\b",
        rf"\b{_AWAS}{_S}(?:u|urban)\b",
    ],
}
_COMPILED = {k: [re.compile(p, re.IGNORECASE) for p in v] for k, v in _PATTERNS.items()}
# "PMAY" / "Awas Yojana" with no Gramin/Urban qualifier: both housing schemes.
_PMAY_FAMILY = [re.compile(r"\bpmay\b", re.IGNORECASE), re.compile(rf"\b{_AWAS}\b", re.IGNORECASE)]


def _specific(text: str) -> tuple[set[str], str]:
    """Schemes named with a specific name, and the text with those names removed."""
    found: set[str] = set()
    remainder = text
    for scheme_id, patterns in _COMPILED.items():
        for pattern in patterns:
            if pattern.search(remainder):
                found.add(scheme_id)
                remainder = pattern.sub(" ", remainder)
    return found, remainder


def detect_schemes(text: str) -> list[str]:
    """scheme_ids named in `text`, sorted. Includes not-indexed ones (e.g. pm_jay)."""
    found, remainder = _specific(text)
    if any(p.search(remainder) for p in _PMAY_FAMILY):
        found.update({"pmay_g", "pmay_u"})
    return sorted(found)


_LABEL_PREFIX = re.compile(r"^\s*([^:\n]{1,40}?)\s*:\s*")


def leading_label(text: str) -> set[str]:
    """Schemes named in a label at the start of a sentence ("PMAY-U 2.0: ..."). Empty if
    there is no such label; a bare "PMAY:" names no specific scheme and counts as none."""
    m = _LABEL_PREFIX.match(text)
    return _specific(m.group(1))[0] if m else set()


def with_label(text: str, scheme_id: str) -> str:
    return f"{SCHEME_LABELS[scheme_id]}: {text.lstrip()}"
