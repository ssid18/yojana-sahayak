"""Fixed texts of the chat (approved wordings). No LLM writes these."""

from app.eligibility.attributes import FAMILY_MEANS

SCHEME_OPTIONS = {  # no scheme named, or several
    "pm_kisan": "PM-KISAN",
    "pmay_u": "PMAY-U 2.0 (urban housing)",
    "pmay_g": "PMAY-G (rural housing)",
}
PMAY_OPTIONS = {"pmay_u": "PMAY-U 2.0 (urban)", "pmay_g": "PMAY-G (rural)"}  # "PM Awas Yojana"

WHICH_SCHEME = "Which scheme should I check?"
WHICH_PMAY = "PM Awas Yojana has an urban and a rural scheme. Which one?"
STOP_HINT = "(skip = don't know, /cancel = stop the check)"  # after a reply hint
LIMIT = "That's the most questions I ask in one check."
RESULT_SO_FAR = "Here is the result so far:"
OUT_OF_SCOPE = (
    "I can only help with PM-KISAN, PMAY-U 2.0 and PMAY-G: questions about these schemes, "
    "or checking whether you may qualify."
)
NO_RULES = "I can check eligibility only for PM-KISAN, PMAY-U 2.0 and PMAY-G."
UNAVAILABLE = (
    "Sorry, I can't answer questions right now. Please try again later. "
    "A check you have started still works."
)
RESET = "Done. I've forgotten this conversation."
START = (  # /start, and what the bot does
    "I answer questions about PM-KISAN, PMAY-U 2.0 and PMAY-G from the official documents, "
    "with sources, and can check whether you may qualify. Questions you ask are sent to an AI "
    "service to find the answer; your answers to my eligibility questions are not. Your "
    "answers are kept only for this conversation, for at most 30 minutes. Never send Aadhaar, "
    "bank or phone numbers."
)


def intro(scheme_id: str) -> str:
    """Once, before the first question of a check. PMAY-G gets no definition: its document
    has none."""
    parts = ["I'll ask only the questions that can change the result."]
    if scheme_id in FAMILY_MEANS:
        parts.append(f'Here "family" means {FAMILY_MEANS[scheme_id]}.')
    parts.append('Type "skip" if you don\'t know, or /cancel to stop.')
    return " ".join(parts)


def scheme_question(options: dict[str, str], pmay: bool) -> str:
    lines = [WHICH_PMAY if pmay else WHICH_SCHEME]
    lines += [f"  {i}. {label}" for i, label in enumerate(options.values(), 1)]
    return "\n".join(lines)
