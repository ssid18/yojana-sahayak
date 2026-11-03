"""Deterministic citation integrity checks, run on every answer (context.md §11).

An answer is rejected if any of these hold (§11, unchanged):
  R1 A factual sentence has no citation.
  R2 A cited chunk_id doesn't exist.
  R3 A cited chunk_id wasn't in this request's retrieved set (this also covers chunks
     from another scheme or an unrelated document version).
  R4 A cited chunk has is_current=false.
  R5 A cited chunk's document version isn't the current version in the manifest.
Scheme rule (§11, approved for step 4):
  S1 All citations within one sentence must share one scheme_id.
  S2 A scheme label the model wrote at the start of a sentence must match the scheme
     derived from its citations (otherwise the sentence is rejected).
  In an answer whose citations span several schemes, code prepends the canonical label
  to every unlabelled cited sentence (`apply_labels`); the LLM never decides a
  sentence's scheme.
Warning (developer view only, never blocks): a sentence marked is_factual=false that
contains "₹", a digit or "%" (W1).
Also invalid: abstain=false with zero sentences (EMPTY). abstain=true is authoritative.

Integrity is not support: a valid chunk_id never proves the passage backs the claim.
"""

import re
from collections.abc import Callable

from pydantic import BaseModel

from app.models import AnswerSentence, RAGAnswer
from app.retrieval.schemes import leading_label, with_label
from app.vectorstore import ChunkPayload, point_id

RULES = {
    "R1": "factual sentence has no citation",
    "R2": "cited chunk_id doesn't exist",
    "R3": "cited chunk_id wasn't in this request's retrieved set",
    "R4": "cited chunk has is_current=false",
    "R5": "cited chunk's document version isn't the current manifest version",
    "S1": "citations in one sentence span more than one scheme_id",
    "S2": "sentence label conflicts with the scheme of its citations",
    "EMPTY": "abstain=false with zero sentences",
}
_NUMERIC = re.compile(r"[₹%\d]")

ChunkLookup = Callable[[list[str]], dict[str, ChunkPayload]]


class Failure(BaseModel):
    sentence: int  # index in the answer; -1 for answer-level problems
    rule: str
    chunk_id: str | None = None
    detail: str


class IntegrityWarning(BaseModel):
    sentence: int
    code: str
    detail: str


class Validation(BaseModel):
    failures: list[Failure] = []
    warnings: list[IntegrityWarning] = []
    sentence_schemes: dict[int, str | None] = {}  # citation-derived scheme per sentence

    @property
    def valid(self) -> bool:
        return not self.failures

    def failing_sentences(self) -> set[int]:
        return {f.sentence for f in self.failures if f.sentence >= 0}


class LabelChange(BaseModel):
    sentence: int
    scheme_id: str
    action: str  # "added"
    text_after: str


def validate_answer(
    answer: RAGAnswer,
    retrieved_ids: set[str],
    lookup: ChunkLookup,
    manifest_versions: dict[str, int],
) -> Validation:
    result = Validation()
    if answer.abstain:
        return result  # authoritative; sentences are ignored
    if not answer.sentences:
        result.failures.append(Failure(sentence=-1, rule="EMPTY", detail=RULES["EMPTY"]))
        return result

    cited = sorted({c for s in answer.sentences for c in s.citations})
    found = lookup(cited) if cited else {}

    for i, sentence in enumerate(answer.sentences):
        fail = result.failures.append
        if sentence.is_factual and not sentence.citations:
            fail(Failure(sentence=i, rule="R1", detail=RULES["R1"]))
        if not sentence.is_factual and _NUMERIC.search(sentence.text):
            result.warnings.append(
                IntegrityWarning(
                    sentence=i,
                    code="W1",
                    detail="is_factual=false sentence contains ₹, a digit or %",
                )
            )
        schemes: set[str] = set()
        for chunk_id in dict.fromkeys(sentence.citations):
            payload = found.get(chunk_id)
            if payload is None:
                fail(Failure(sentence=i, rule="R2", chunk_id=chunk_id, detail=RULES["R2"]))
            if chunk_id not in retrieved_ids:
                fail(Failure(sentence=i, rule="R3", chunk_id=chunk_id, detail=RULES["R3"]))
            if payload is None:
                continue
            schemes.add(payload.scheme_id)
            if not payload.is_current:
                fail(Failure(sentence=i, rule="R4", chunk_id=chunk_id, detail=RULES["R4"]))
            current = manifest_versions.get(payload.doc_id)
            if current != payload.version:
                fail(
                    Failure(
                        sentence=i,
                        rule="R5",
                        chunk_id=chunk_id,
                        detail=f"{RULES['R5']} (chunk v{payload.version}, manifest v{current})",
                    )
                )
        if len(schemes) > 1:
            fail(
                Failure(
                    sentence=i, rule="S1", detail=f"{RULES['S1']}: {', '.join(sorted(schemes))}"
                )
            )
            result.sentence_schemes[i] = None
        else:
            scheme = next(iter(schemes), None)
            result.sentence_schemes[i] = scheme
            label = leading_label(sentence.text)
            if scheme and label and label != {scheme}:
                fail(
                    Failure(
                        sentence=i,
                        rule="S2",
                        detail=f"{RULES['S2']}: label {', '.join(sorted(label))}, cites {scheme}",
                    )
                )
    return result


def apply_labels(
    sentences: list[AnswerSentence], schemes: list[str | None]
) -> tuple[list[AnswerSentence], list[LabelChange]]:
    """In a multi-scheme answer, prepend the canonical label (from citations) to every
    cited sentence without one. Labels that conflict were already rejected (S2)."""
    if len({s for s in schemes if s}) <= 1:
        return sentences, []
    out, changes = [], []
    for i, (sentence, scheme) in enumerate(zip(sentences, schemes, strict=True)):
        if scheme and not leading_label(sentence.text):
            text = with_label(sentence.text, scheme)
            out.append(sentence.model_copy(update={"text": text}))
            changes.append(
                LabelChange(sentence=i, scheme_id=scheme, action="added", text_after=text)
            )
        else:
            out.append(sentence)
    return out, changes


def qdrant_lookup(client, collection: str) -> ChunkLookup:  # noqa: ANN001
    """Fetch cited chunks from Qdrant by point id = uuid5(chunk_id)."""

    def lookup(chunk_ids: list[str]) -> dict[str, ChunkPayload]:
        points = client.retrieve(
            collection, ids=[point_id(c) for c in chunk_ids], with_payload=True
        )
        payloads = [ChunkPayload(**p.payload) for p in points]
        return {p.chunk_id: p for p in payloads if p.chunk_id in chunk_ids}

    return lookup
