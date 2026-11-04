"""Baseline RAG answer: retrieve -> generate (strict JSON) -> validate -> recover (§11).

Sequence:
0. Question names only schemes with nothing indexed (e.g. pm_jay) -> abstain, no LLM.
   No retrieved chunks -> abstain, no LLM.
1. Generate and validate (rules R1-R5, S1, S2, EMPTY; `abstain=true` is authoritative).
2. Invalid or unparseable -> retry once, adding a code-generated list of violations.
3. Still unparseable -> abstain. Still invalid -> drop every sentence with any failure.
4. In a multi-scheme answer, prepend the citation-derived label to unlabelled cited
   sentences. Re-check; if no factual sentence remains -> abstain.
Warnings (W1) are recorded for the developer view and never change the outcome.
Source links come from indexed payloads (`source_url#page=<page_start>`), never the LLM.
5. Only for an answered result, after validation: attach the owner-written
   `staleness_notice` (sources.csv) of each distinct cited document, once. Notices are
   shown before the answer sentences. They are application output, not model output,
   and play no part in validation.
"""

import time
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from app.llm.provider import LLMError, LLMProvider
from app.models import RAG_ANSWER_SCHEMA, AnswerSentence, RAGAnswer
from app.rag.citations import (
    ChunkLookup,
    Failure,
    IntegrityWarning,
    LabelChange,
    Validation,
    apply_labels,
    validate_answer,
)
from app.retrieval.dense import DenseRetriever, Retrieval
from app.retrieval.schemes import SCHEME_LABELS
from ingestion.manifest import ManifestRow
from ingestion.sources import SCHEME_NAMES

PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"
DEFAULT_PROMPT_VERSION = "answer_v2"
ABSTAIN_MESSAGE = "I can't answer this from the documents indexed so far."

_FEEDBACK = {
    "R1": "is marked factual but has no citation",
    "R2": "cites {chunk_id}, which does not exist",
    "R3": "cites {chunk_id}, which is not one of the passages provided",
    "R4": "cites {chunk_id}, which is not a current passage",
    "R5": "cites {chunk_id}, which is not from the current document version",
    "S1": "cites passages from more than one scheme",
    "S2": "starts with a scheme label that does not match the scheme of its citations",
    "EMPTY": "the answer has no sentences but abstain is false",
}


class Citation(BaseModel):
    number: int
    chunk_id: str
    scheme_id: str
    doc_id: str
    document_title: str
    section: str
    page_start: int
    page_end: int
    version: int
    link: str | None  # built from the indexed payload; None if no usable URL
    last_checked: str | None  # manifest downloaded_at (date)


class SourceNotice(BaseModel):
    doc_id: str
    text: str  # from sources.csv `staleness_notice`; deterministic, not LLM output


class FinalSentence(BaseModel):
    text: str
    is_factual: bool
    chunk_ids: list[str]
    citation_numbers: list[int]
    scheme_id: str | None


class Attempt(BaseModel):
    number: int
    parsed: bool
    parse_error: str | None = None
    abstain: bool | None = None
    sentences: int = 0
    failures: list[Failure] = []
    warnings: list[IntegrityWarning] = []
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    finish_reason: str | None = None
    transport_retries: int = 0
    rate_limits: list[dict[str, str]] = []  # Groq rate-limit headers per HTTP attempt


class Dropped(BaseModel):
    sentence: int
    text: str
    rules: list[str]


class AnswerResult(BaseModel):
    question: str
    status: Literal["answered", "abstained", "error"]
    abstain_source: (
        Literal["not_indexed", "no_chunks", "model", "unparseable", "integrity", "no_factual"]
        | None
    ) = None
    abstain_reason: str | None = None
    error: str | None = None
    sentences: list[FinalSentence] = []
    citations: list[Citation] = []
    retrieval: Retrieval | None = None
    attempts: list[Attempt] = []
    retried: bool = False
    dropped: list[Dropped] = []
    labels_added: list[LabelChange] = []
    labels_rejected: list[Failure] = []
    warnings: list[IntegrityWarning] = []  # developer view only
    notices: list[SourceNotice] = []  # user-facing, answered results only; shown before the answer
    model: str | None = None
    prompt_version: str = DEFAULT_PROMPT_VERSION
    timings_ms: dict[str, float] = {}


def system_prompt(today: date, version: str = DEFAULT_PROMPT_VERSION) -> str:
    labels = ", ".join(f'"{label}:"' for k, label in SCHEME_LABELS.items() if k != "pm_jay")
    text = (PROMPT_DIR / f"{version}.md").read_text(encoding="utf-8")
    return text.replace("{today}", today.isoformat()).replace("{labels}", labels)


def user_message(question: str, retrieval: Retrieval) -> str:
    scope = retrieval.scope
    named = ", ".join(f"{SCHEME_LABELS[s]} ({s})" for s in retrieval.queried)
    if scope.mode == "unscoped":
        intro = f"The question names no scheme. Passages come from: {named}."
    else:
        intro = f"Passages come from: {named}."
    blocks = []
    for c in retrieval.chunks:
        p = c.payload
        pages = f"{p.page_start}" if p.page_start == p.page_end else f"{p.page_start}-{p.page_end}"
        blocks.append(
            f"[chunk_id: {p.chunk_id}]\n"
            f"Scheme: {SCHEME_LABELS[p.scheme_id]} - {SCHEME_NAMES[p.scheme_id]} | "
            f"Document: {p.document_title} | Section: {p.section} | Pages: {pages}\n"
            f"{p.text}"
        )
    return f"Question: {question}\n\n{intro}\n\nPassages:\n\n" + "\n\n---\n\n".join(blocks)


def feedback_message(validation: Validation | None, parse_error: str | None) -> str:
    lines = ["Your previous answer was rejected by automatic checks:"]
    if parse_error is not None:
        lines.append("- it was not valid JSON in the required format")
    for f in validation.failures if validation else []:
        where = "the answer" if f.sentence < 0 else f"sentence {f.sentence + 1}"
        lines.append(f"- {where} {_FEEDBACK[f.rule].format(chunk_id=f.chunk_id)}")
    lines.append(
        "Return a corrected answer in the same JSON format, following every rule. "
        "If the passages do not support an answer, abstain."
    )
    return "\n".join(lines)


def _abstain(result: AnswerResult, source: str, reason: str | None) -> AnswerResult:
    result.status, result.abstain_source, result.abstain_reason = "abstained", source, reason
    result.sentences, result.citations = [], []
    return result


def answer_question(
    question: str,
    *,
    retriever: DenseRetriever,
    llm: LLMProvider,
    lookup: ChunkLookup,
    manifest: dict[str, ManifestRow],
    scheme: str | None = None,
    top_k: int | None = None,
    today: date | None = None,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    notices: dict[str, str] | None = None,
) -> AnswerResult:
    started = time.perf_counter()
    result = AnswerResult(
        question=question, status="abstained", model=llm.model, prompt_version=prompt_version
    )
    retrieval = retriever.retrieve(question, scheme=scheme, top_k=top_k)
    result.retrieval = retrieval
    result.timings_ms["retrieval"] = retrieval.duration_ms

    if not retrieval.scope.schemes and retrieval.scope.not_indexed:
        names = ", ".join(SCHEME_LABELS[s] for s in retrieval.scope.not_indexed)
        result.timings_ms["total"] = round((time.perf_counter() - started) * 1000, 1)
        return _abstain(result, "not_indexed", f"{names}: no documents indexed yet")
    if not retrieval.chunks:
        result.timings_ms["total"] = round((time.perf_counter() - started) * 1000, 1)
        return _abstain(result, "no_chunks", "no passages retrieved")

    retrieved_ids = {c.chunk_id for c in retrieval.chunks}
    versions = {doc_id: row.version for doc_id, row in manifest.items()}
    messages = [
        {"role": "system", "content": system_prompt(today or date.today(), prompt_version)},
        {"role": "user", "content": user_message(question, retrieval)},
    ]
    answer: RAGAnswer | None = None
    validation: Validation | None = None
    for number in (1, 2):
        try:
            resp = llm.complete_json(messages, RAG_ANSWER_SCHEMA, "rag_answer")
        except LLMError as exc:
            result.status, result.error = "error", str(exc)
            return result
        attempt = Attempt(
            number=number,
            parsed=False,
            latency_s=resp.latency_s,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            reasoning_tokens=resp.reasoning_tokens,
            finish_reason=resp.finish_reason,
            transport_retries=resp.transport_retries,
            rate_limits=resp.rate_limits,
        )
        answer, validation, parse_error = None, None, None
        try:
            answer = RAGAnswer.model_validate_json(resp.content)
        except (ValidationError, ValueError) as exc:
            parse_error = type(exc).__name__
        if answer is not None:
            validation = validate_answer(answer, retrieved_ids, lookup, versions)
            attempt.parsed, attempt.abstain = True, answer.abstain
            attempt.sentences = len(answer.sentences)
            attempt.failures, attempt.warnings = validation.failures, validation.warnings
        attempt.parse_error = parse_error
        result.attempts.append(attempt)
        result.labels_rejected += [f for f in attempt.failures if f.rule == "S2"]
        if answer is not None and (answer.abstain or validation.valid):
            break
        if number == 1:
            result.retried = True
            messages += [
                {"role": "assistant", "content": resp.content},
                {"role": "user", "content": feedback_message(validation, parse_error)},
            ]
    result.timings_ms["llm"] = round(sum(a.latency_s for a in result.attempts) * 1000, 1)
    result.timings_ms["total"] = round((time.perf_counter() - started) * 1000, 1)

    if answer is None:
        return _abstain(result, "unparseable", "model output could not be parsed after retry")
    if answer.abstain:
        result.warnings = validation.warnings
        return _abstain(result, "model", answer.abstain_reason)

    failing = validation.failing_sentences()
    kept_idx = [i for i in range(len(answer.sentences)) if i not in failing]
    for i in sorted(failing):
        rules = sorted({f.rule for f in validation.failures if f.sentence == i})
        result.dropped.append(Dropped(sentence=i, text=answer.sentences[i].text, rules=rules))

    kept = [answer.sentences[i] for i in kept_idx]
    schemes = [validation.sentence_schemes.get(i) for i in kept_idx]
    labelled, changes = apply_labels(kept, schemes)
    result.labels_added = [c.model_copy(update={"sentence": kept_idx[c.sentence]}) for c in changes]

    final = RAGAnswer(sentences=labelled, abstain=False, abstain_reason=None)
    if labelled:
        check = validate_answer(final, retrieved_ids, lookup, versions)
        if not check.valid:  # cannot happen: kept sentences passed every rule
            return _abstain(result, "integrity", "final answer failed re-validation")
        result.warnings = check.warnings
    if not any(s.is_factual for s in labelled):
        source = "integrity" if result.dropped else "no_factual"
        return _abstain(result, source, "no valid factual sentence remains")

    _attach_citations(result, labelled, schemes, retrieval, manifest)
    result.status = "answered"
    result.notices = source_notices(result.citations, notices or {})
    return result


def _attach_citations(
    result: AnswerResult,
    sentences: list[AnswerSentence],
    schemes: list[str | None],
    retrieval: Retrieval,
    manifest: dict[str, ManifestRow],
) -> None:
    by_id = {c.chunk_id: c.payload for c in retrieval.chunks}
    numbers: dict[str, int] = {}
    for sentence, scheme in zip(sentences, schemes, strict=True):
        ids = list(dict.fromkeys(sentence.citations))
        for chunk_id in ids:
            if chunk_id in numbers:
                continue
            numbers[chunk_id] = len(numbers) + 1
            p = by_id[chunk_id]
            row = manifest.get(p.doc_id)
            result.citations.append(
                Citation(
                    number=numbers[chunk_id],
                    chunk_id=chunk_id,
                    scheme_id=p.scheme_id,
                    doc_id=p.doc_id,
                    document_title=p.document_title,
                    section=p.section,
                    page_start=p.page_start,
                    page_end=p.page_end,
                    version=p.version,
                    link=source_link(p.source_url, p.page_start),
                    last_checked=row.downloaded_at[:10] if row and row.downloaded_at else None,
                )
            )
        result.sentences.append(
            FinalSentence(
                text=sentence.text,
                is_factual=sentence.is_factual,
                chunk_ids=ids,
                citation_numbers=[numbers[c] for c in ids],
                scheme_id=scheme,
            )
        )


def source_link(source_url: str, page: int) -> str | None:
    """`source_url#page=N` from the indexed payload; None rather than a guessed link."""
    if not source_url or not source_url.startswith("https://"):
        return None
    return f"{source_url}#page={page}"


def source_notices(citations: list[Citation], notices: dict[str, str]) -> list[SourceNotice]:
    """One notice per distinct cited document that has one, in citation order."""
    out: list[SourceNotice] = []
    for c in citations:
        text = notices.get(c.doc_id, "").strip()
        if text and all(n.doc_id != c.doc_id for n in out):
            out.append(SourceNotice(doc_id=c.doc_id, text=text))
    return out


def load_notices(sources_csv: Path) -> dict[str, str]:
    """doc_id -> staleness_notice from sources.csv (read at answer time)."""
    from ingestion.sources import load_sources

    return {r.doc_id: r.staleness_notice for r in load_sources(sources_csv) if r.staleness_notice}
