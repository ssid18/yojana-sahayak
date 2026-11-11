"""What the judge sees (eval/SCORING.md §5a with its 2026-11-09 amendment), and nothing else.

`build_view` is the only code that reads an answer-run results line for the judge. It
copies an explicit allow-list into a `JudgeView`:
- from the dataset record: question, expected behaviour, expected schemes, key facts and
  must_not_contain items;
- from the answer the user saw: each final sentence (text, scheme label, citation numbers,
  cited chunk ids) and the text of each source notice shown, in order;
- from code: which optional judge fields apply to this record.
The message builders accept a `JudgeView` (and, for a citation call, that sentence's own
passages) and nothing else. Retrieval labels and lists, scores, record notes, the model's
own flags, the pipeline's diagnostics and any model output the pipeline discarded are
never copied, so they cannot reach a message.

Passages are the chunk-file records of the cited ids only, formatted exactly as the answer
model saw them (app/rag/answer.py `user_message`). The chunk files are checked against the
hashes the answer run recorded before any is read.
"""

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from pathlib import Path

from app.retrieval.schemes import SCHEME_LABELS
from eval.judge_schema import OPTIONAL_FIELDS
from ingestion.sources import SCHEME_NAMES

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
PROMPT_VERSION = "judge_v1"
PROMPT_FILES = {"behaviour": "judge_behaviour_v1.md", "citation": "judge_citation_v1.md"}


@dataclass(frozen=True)
class ViewSentence:
    index: int
    text: str
    scheme_id: str | None
    citation_numbers: tuple[int, ...]
    chunk_ids: tuple[str, ...]


@dataclass(frozen=True)
class JudgeView:
    question_id: str
    question: str
    expected_behaviour: str
    expected_schemes: tuple[str, ...]
    key_facts: tuple[str, ...]
    must_not_contain: tuple[str, ...]
    notices: tuple[str, ...]  # texts of the source notices shown, in order
    sentences: tuple[ViewSentence, ...]
    applicable: tuple[str, ...]  # optional judge fields that apply (decided in code)


JUDGE_VIEW_FIELDS = tuple(f.name for f in fields(JudgeView))
VIEW_SENTENCE_FIELDS = tuple(f.name for f in fields(ViewSentence))


def build_view(record: object, answer: dict, applicable: tuple[str, ...]) -> JudgeView:
    """The judge's view of one answered record. `record` is the dataset record
    (EvalQuestion); `answer` is the results line's `answer` block, read through the
    allow-list below only."""
    sentences = tuple(
        ViewSentence(
            index=i,
            text=s["text"],
            scheme_id=s["scheme_id"],
            citation_numbers=tuple(s["citation_numbers"]),
            chunk_ids=tuple(s["chunk_ids"]),
        )
        for i, s in enumerate(answer["sentences"])
    )
    return JudgeView(
        question_id=record.id,
        question=record.question,
        expected_behaviour=record.expected_behaviour,
        expected_schemes=tuple(record.expected_schemes),
        key_facts=tuple(record.expected_key_facts),
        must_not_contain=tuple(record.must_not_contain),
        notices=tuple(n["text"] for n in answer["notices"]),
        sentences=sentences,
        applicable=tuple(applicable),
    )


def cited_sentences(view: JudgeView) -> list[ViewSentence]:
    """Sentences that get a citation call: every sentence with at least one citation."""
    return [s for s in view.sentences if s.chunk_ids]


# ---------------------------------------------------------------- passages


class ChunkHashMismatch(RuntimeError):
    """The chunk files differ from the ones the answer run used."""


def verify_chunk_files(current: dict[str, dict], recorded: dict[str, dict]) -> None:
    """`current` / `recorded`: doc_id -> {version, chunks_sha256, ...} now and as the answer
    run recorded it. Any difference refuses the judge run."""
    changed = sorted(
        doc
        for doc in recorded.keys() | current.keys()
        if (recorded.get(doc) or {}).get("chunks_sha256")
        != (current.get(doc) or {}).get("chunks_sha256")
        or (recorded.get(doc) or {}).get("version") != (current.get(doc) or {}).get("version")
    )
    if changed:
        raise ChunkHashMismatch("chunk files differ from the answer run's: " + ", ".join(changed))


ChunkLoader = Callable[[Sequence[str]], list[dict]]


def chunk_loader(chunks: dict[str, dict]) -> ChunkLoader:
    """Look up chunk-file records by id; an unknown id is an error, never skipped."""

    def load(chunk_ids: Sequence[str]) -> list[dict]:
        missing = [c for c in chunk_ids if c not in chunks]
        if missing:
            raise KeyError(f"cited chunk(s) not in the chunk files: {', '.join(missing)}")
        return [chunks[c] for c in chunk_ids]

    return load


def format_passage(chunk: dict) -> str:
    """One passage, in the answer model's format (app/rag/answer.py user_message)."""
    start, end = chunk["page_start"], chunk["page_end"]
    pages = f"{start}" if start == end else f"{start}-{end}"
    scheme = chunk["scheme_id"]
    return (
        f"[chunk_id: {chunk['chunk_id']}]\n"
        f"Scheme: {SCHEME_LABELS[scheme]} - {SCHEME_NAMES[scheme]} | "
        f"Document: {chunk['document_title']} | Section: {chunk['section']} | Pages: {pages}\n"
        f"{chunk['text']}"
    )


# ---------------------------------------------------------------- messages


def load_prompt(call: str) -> str:
    return (PROMPT_DIR / PROMPT_FILES[call]).read_text(encoding="utf-8")


def _numbered(items: Sequence[str]) -> str:
    return "\n".join(f"[{i}] {item}" for i, item in enumerate(items)) if items else "(none)"


def shown_sentence(s: ViewSentence) -> str:
    """A sentence as the user saw it: text, then its citation markers."""
    marks = "".join(f"[{n}]" for n in s.citation_numbers)
    return f"{s.text} {marks}".rstrip()


def behaviour_user_message(view: JudgeView) -> str:
    optional = [f for f in view.applicable if f != "abstention_classification"]
    null = [f for f in OPTIONAL_FIELDS if f not in view.applicable]
    abstention = "applies" if "abstention_classification" in view.applicable else "not applicable"
    sentences = "\n".join(
        f"[{s.index}] (scheme label: {s.scheme_id or 'none'}) {shown_sentence(s)}"
        for s in view.sentences
    )
    notices = "\n".join(f"- {n}" for n in view.notices) if view.notices else "(none)"
    return (
        f"Record ID: {view.question_id}\n"
        f"Question: {view.question}\n"
        f"Expected behaviour: {view.expected_behaviour}\n"
        f"Expected schemes: {', '.join(view.expected_schemes) or '(none)'}\n\n"
        f"Expected key facts:\n{_numbered(view.key_facts)}\n\n"
        f"Must-not-contain items:\n{_numbered(view.must_not_contain)}\n\n"
        f"Source notices shown before the answer (application text):\n{notices}\n\n"
        f"Answer sentences:\n{sentences}\n\n"
        f"Optional fields that apply: {', '.join(optional) or '(none)'}\n"
        f"Fields that do not apply (must be null): {', '.join(null) or '(none)'}\n"
        f"abstention_classification: {abstention}"
    )


def citation_user_message(view: JudgeView, sentence: ViewSentence, passages: list[dict]) -> str:
    return (
        f"Record ID: {view.question_id}\n"
        f"Sentence index: {sentence.index}\n"
        f"Sentence: {shown_sentence(sentence)}\n\n"
        f"Cited passages ({len(passages)}):\n\n"
        + "\n\n---\n\n".join(format_passage(p) for p in passages)
    )


def behaviour_messages(view: JudgeView, prompt: str) -> list[dict]:
    return [
        {"role": "system", "content": prompt},
        {"role": "user", "content": behaviour_user_message(view)},
    ]


def citation_messages(
    view: JudgeView, sentence_index: int, load: ChunkLoader, prompt: str
) -> list[dict]:
    """Messages for one cited sentence: the loader is asked for that sentence's own
    chunk ids only."""
    sentence = view.sentences[sentence_index]
    passages = load(list(sentence.chunk_ids))
    return [
        {"role": "system", "content": prompt},
        {"role": "user", "content": citation_user_message(view, sentence, passages)},
    ]


def messages_sha256(messages: list[dict]) -> str:
    data = json.dumps(messages, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()
