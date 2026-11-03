"""Fakes for step 4 tests: payloads, LLM, retriever. Fictional content only."""

import json

from app.llm.provider import LLMError, LLMResponse
from app.retrieval.dense import Retrieval, RetrievedChunk, resolve_scope
from app.vectorstore import ChunkPayload
from ingestion.manifest import ManifestRow

DOCS = {  # scheme_id -> doc_id (fictional documents)
    "pm_kisan": "doc_kisan",
    "pmay_g": "doc_gramin",
    "pmay_u": "doc_urban",
}


def payload(
    chunk_id: str,
    scheme_id: str = "pmay_u",
    *,
    version: int = 1,
    is_current: bool = True,
    text: str = "Test Scheme Alpha gives each member a blue card.",
    page: int = 3,
    source_url: str | None = None,
    chunk_index: int = 0,
) -> ChunkPayload:
    doc_id = DOCS[scheme_id]
    return ChunkPayload(
        chunk_id=chunk_id,
        doc_id=doc_id,
        scheme_id=scheme_id,
        document_title=f"Test document {doc_id}",
        doc_type="guideline",
        source_url=source_url or f"https://example.gov.in/{doc_id}.pdf",
        version=version,
        chunker_version=1,
        chunk_index=chunk_index,
        page_start=page,
        page_end=page,
        section="Test section",
        content_type="text",
        context_header="Scheme: Test | Document: Test | Section: Test section",
        text=text,
        token_count=len(text.split()),
        is_current=is_current,
        embedding_model="fake",
        embedding_revision="fake",
        content_hash="0" * 64,
        indexed_at="2026-11-03T00:00:00+00:00",
    )


def manifest(versions: dict[str, int] | None = None) -> dict[str, ManifestRow]:
    versions = versions or {}
    return {
        doc_id: ManifestRow(
            doc_id=doc_id,
            scheme_id=scheme_id,
            document_title=f"Test document {doc_id}",
            version=versions.get(doc_id, 1),
            source_url=f"https://example.gov.in/{doc_id}.pdf",
            downloaded_at="2026-11-03T06:00:00+00:00",
            content_hash="0" * 64,
        )
        for scheme_id, doc_id in DOCS.items()
    }


def lookup_from(*payloads: ChunkPayload):  # noqa: ANN201
    store = {p.chunk_id: p for p in payloads}
    return lambda ids: {i: store[i] for i in ids if i in store}


def answer_json(*sentences: tuple[str, bool, list[str]], abstain: bool = False, reason=None) -> str:  # noqa: ANN001
    return json.dumps(
        {
            "sentences": [{"text": t, "is_factual": f, "citations": c} for t, f, c in sentences],
            "abstain": abstain,
            "abstain_reason": reason,
        }
    )


class FakeLLM:
    """Returns scripted outputs in order (str = content, Exception = raised)."""

    def __init__(self, *outputs: str | Exception) -> None:
        self.model = "fake-llm"
        self.outputs = list(outputs)
        self.calls: list[list[dict]] = []

    def complete_json(self, messages: list[dict], schema: dict, name: str) -> LLMResponse:
        self.calls.append([dict(m) for m in messages])
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return LLMResponse(
            content=out, model=self.model, latency_s=0.1, prompt_tokens=100, completion_tokens=20
        )


class FakeRetriever:
    """Real scope resolution over preset chunks (no embedding, no Qdrant)."""

    def __init__(self, chunks: list[ChunkPayload], indexed: list[str] | None = None) -> None:
        self.chunks = chunks
        self.indexed = indexed or sorted(DOCS)

    def retrieve(self, question: str, scheme=None, top_k=None) -> Retrieval:  # noqa: ANN001
        scope = resolve_scope(question, scheme, self.indexed)
        picked = [
            RetrievedChunk(payload=p, score=0.9 - i * 0.01)
            for i, p in enumerate(self.chunks)
            if p.scheme_id in scope.schemes
        ]
        return Retrieval(
            scope=scope,
            chunks=picked,
            queried=list(scope.schemes),
            hits_per_scheme={s: sum(1 for c in picked if c.scheme_id == s) for s in scope.schemes},
        )


def llm_error() -> LLMError:
    return LLMError("Groq HTTP 503: unavailable")
