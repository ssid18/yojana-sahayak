"""Retrieval: scope, is_current filter, per-scheme retrieval + merge, hybrid search with
Reciprocal Rank Fusion and cross-encoder reranking (temp Qdrant, fake vectors, a fake
scorer; no model)."""

import math
from collections.abc import Sequence

import pytest
from qdrant_client import models

from app.config import Settings
from app.embeddings.bge_m3 import DENSE_DIM, Embedding
from app.retrieval.dense import (
    DenseRetriever,
    RetrievedChunk,
    ScopeError,
    merge_per_scheme,
    resolve_scope,
)
from app.retrieval.factory import build_retriever
from app.retrieval.hybrid import HybridRetriever, rrf_fuse, sparse_query
from app.retrieval.rerank import RERANKER_FILES, Reranker, fetch_reranker_weights
from app.retrieval.schemes import detect_schemes
from app.vectorstore import DENSE, SPARSE, ensure_collection, open_client, point_id
from tests.rag_fakes import payload

INDEXED = ["pm_kisan", "pmay_g", "pmay_u"]


def vec(**axes: float) -> list[float]:
    v = [0.0] * DENSE_DIM
    for name, w in axes.items():
        v[int(name[1:])] = w
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


# Query sits between axes 0 (pm_kisan) and 1 (pmay_u); pmay_g lives far away on axis 5.
QUERY = vec(a0=1, a1=1)
POINTS = [
    (payload("k1", "pm_kisan", chunk_index=1), vec(a0=1, a1=0.9)),
    (payload("k2", "pm_kisan", chunk_index=2), vec(a0=1, a1=0.7)),
    (payload("k3", "pm_kisan", chunk_index=3), vec(a0=1, a1=0.5)),
    (payload("k4", "pm_kisan", chunk_index=4), vec(a0=1, a1=0.3)),
    (payload("u1", "pmay_u", chunk_index=1), vec(a1=1, a0=0.95)),
    (payload("u2", "pmay_u", chunk_index=2), vec(a1=1, a0=0.8)),
    (payload("u3", "pmay_u", chunk_index=3), vec(a1=1, a0=0.6)),
    (payload("u4", "pmay_u", chunk_index=4), vec(a1=1, a0=0.4)),
    (payload("g1", "pmay_g", chunk_index=1), vec(a5=1, a0=0.2)),
    (payload("g2", "pmay_g", chunk_index=2), vec(a5=1, a0=0.1)),
    (payload("g3", "pmay_g", chunk_index=3), vec(a5=1, a0=0.05)),
    # An old version that would be the best match: must never be returned.
    (payload("u_old", "pmay_u", version=0, is_current=False), QUERY),
]


class FakeQueryEmbedder:
    def embed_query(self, text: str) -> Embedding:
        return Embedding(dense=QUERY, sparse={1: 1.0})


@pytest.fixture
def retriever(settings: Settings):  # noqa: ANN201
    with open_client(settings) as client:
        ensure_collection(client, settings)
        client.upsert(
            settings.qdrant_collection,
            points=[
                models.PointStruct(
                    id=point_id(p.chunk_id),
                    vector={DENSE: v, SPARSE: models.SparseVector(indices=[1], values=[1.0])},
                    payload=p.model_dump(exclude_none=True),
                )
                for p, v in POINTS
            ],
        )
        calls: list[str] = []
        original = client.query_points

        def spy(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
            flt = kwargs["query_filter"]
            keys = {c.key: c.match.value for c in flt.must}
            assert keys["is_current"] is True  # every retrieval filters current chunks
            calls.append(keys["scheme_id"])
            return original(*args, **kwargs)

        client.query_points = spy
        r = DenseRetriever(client, FakeQueryEmbedder(), settings, INDEXED)
        r.calls = calls
        yield r


def ids(retrieval) -> list[str]:  # noqa: ANN001
    return [c.chunk_id for c in retrieval.chunks]


def test_unscoped_housing_question_queries_and_represents_every_scheme(retriever) -> None:  # noqa: ANN001
    """Regression: the ambiguous housing question must never silently omit PMAY-G."""
    r = retriever.retrieve("Who is eligible for a house under the government housing scheme?")
    assert r.scope.mode == "unscoped"
    assert sorted(retriever.calls) == INDEXED and r.queried == INDEXED
    schemes = {c.scheme_id for c in r.chunks}
    assert schemes == set(INDEXED)  # every indexed scheme represented
    assert len(r.chunks) == 8  # 3 x 3 candidates -> top 8
    g = [c for c in r.chunks if c.scheme_id == "pmay_g"]
    assert g[0].chunk_id == "g1" and g[0].guaranteed  # kept although it scores lowest


def test_merge_keeps_guaranteed_slots_and_fills_by_global_score(retriever) -> None:  # noqa: ANN001
    r = retriever.retrieve("Who is eligible for a house?")
    scores = [c.score for c in r.chunks]
    assert scores == sorted(scores, reverse=True)
    assert "u_old" not in ids(r)  # is_current filter
    # 9 candidates (3 per scheme) -> 8: only the lowest-scoring candidate (g3) is left out;
    # g1 is guaranteed, g2 makes it on global score.
    assert set(ids(r)) == {"k1", "k2", "k3", "u1", "u2", "u3", "g1", "g2"}
    assert len(set(ids(r))) == len(ids(r))  # no duplicates


def test_scheme_named_in_question_filters_to_that_scheme(retriever) -> None:  # noqa: ANN001
    r = retriever.retrieve("What are the income limits under PMAY-U 2.0?")
    assert r.scope.mode == "detected" and r.queried == ["pmay_u"] and retriever.calls == ["pmay_u"]
    assert ids(r) == ["u1", "u2", "u3", "u4"]  # top_k within the scheme; old version excluded


def test_explicit_scheme_overrides_detection_with_a_warning(retriever) -> None:  # noqa: ANN001
    r = retriever.retrieve("PMAY-U income limits?", scheme="pmay_g")
    assert r.scope.mode == "explicit" and ids(r) == ["g1", "g2", "g3"]
    assert "overrides" in r.scope.warning


def test_bare_pmay_scopes_to_both_housing_schemes(retriever) -> None:  # noqa: ANN001
    r = retriever.retrieve("Who can get a house under PMAY?")
    assert r.queried == ["pmay_g", "pmay_u"] and r.scope.per_scheme
    assert {c.scheme_id for c in r.chunks} == {"pmay_g", "pmay_u"}
    assert len(r.chunks) == 6  # 3 per scheme, at most top_k


def test_not_indexed_scheme_is_not_searched(retriever) -> None:  # noqa: ANN001
    r = retriever.retrieve("What does Ayushman Bharat PM-JAY cover?")
    assert r.chunks == [] and r.scope.not_indexed == ["pm_jay"] and retriever.calls == []


def test_explicit_scheme_must_be_indexed() -> None:
    with pytest.raises(ScopeError, match="not indexed"):
        resolve_scope("anything", "pm_jay", INDEXED)


def test_merge_reports_a_scheme_with_no_results() -> None:
    def rc(cid: str, scheme: str, score: float) -> RetrievedChunk:
        return RetrievedChunk(payload=payload(cid, scheme), score=score)

    final, notes = merge_per_scheme(
        {
            "pmay_u": [rc("u1", "pmay_u", 0.9)],
            "pmay_g": [],
            "pm_kisan": [rc("k1", "pm_kisan", 0.5)],
        },
        top_k=8,
        min_per_scheme=1,
    )
    assert [c.chunk_id for c in final] == ["u1", "k1"]
    assert "pmay_g: queried, no current chunks returned" in notes


def test_scheme_name_detection() -> None:
    cases = {
        "How much does a PMAY-G beneficiary get?": ["pmay_g"],
        "PM Kisan eKYC": ["pm_kisan"],
        "Pradhan Mantri Awaas Yojana - Gramin": ["pmay_g"],
        "Awaas+ 2024 survey": ["pmay_g"],
        "PMAY-U 2.0 income limits": ["pmay_u"],
        "Tell me about PMAY": ["pmay_g", "pmay_u"],
        "Awas Yojana eligibility": ["pmay_g", "pmay_u"],
        "Ayushman Bharat cover": ["pm_jay"],
        "rural housing for farmers": [],
        "PMAY gives houses": ["pmay_g", "pmay_u"],
    }
    for text, expected in cases.items():
        assert detect_schemes(text) == expected, text


def test_retrieval_limits_are_validated() -> None:
    with pytest.raises(ValueError):
        Settings(_env_file=None, retrieval_min_per_scheme=4, retrieval_per_scheme_k=3)
    with pytest.raises(ValueError):
        Settings(_env_file=None, retrieval_per_scheme_k=9, retrieval_top_k=8)
    with pytest.raises(ValueError):
        Settings(_env_file=None, retrieval_candidates_k=2, retrieval_per_scheme_k=3)
    with pytest.raises(ValueError):
        Settings(_env_file=None, retrieval_rrf_k=0)
    defaults = Settings(_env_file=None)
    assert (defaults.retrieval_mode, defaults.retrieval_rerank) == ("dense", False)


# ---------------------------------------------------------------- hybrid search (RRF)


def rc(cid: str, scheme: str = "pm_kisan", index: int = 0, score: float = 0.0) -> RetrievedChunk:
    return RetrievedChunk(payload=payload(cid, scheme, chunk_index=index), score=score)


def test_rrf_scores_are_sums_of_reciprocal_ranks() -> None:
    dense = [rc("a", index=1), rc("b", index=2), rc("c", index=3)]
    sparse = [rc("b", index=2), rc("d", index=4)]
    fused = rrf_fuse([dense, sparse], k=60)
    assert [c.chunk_id for c in fused] == ["b", "a", "d", "c"]
    scores = {c.chunk_id: c.score for c in fused}
    assert scores == pytest.approx({"a": 1 / 61, "b": 1 / 62 + 1 / 61, "c": 1 / 63, "d": 1 / 62})


def test_rrf_ties_follow_the_dense_order_rule_and_need_no_second_list() -> None:
    # equal ranks in two lists -> equal scores; scheme, document and chunk index decide
    fused = rrf_fuse([[rc("x", index=5)], [rc("y", index=2)]], k=60)
    assert [c.chunk_id for c in fused] == ["y", "x"]
    assert [c.chunk_id for c in rrf_fuse([[rc("a", index=1), rc("b", index=2)], []], k=1)] == [
        "a",
        "b",
    ]


def test_the_sparse_query_has_the_indexed_shape() -> None:
    q = sparse_query({42: 0.5, 7: 0.25})
    assert (q.indices, q.values) == ([7, 42], [0.25, 0.5])


TOKEN = 7  # the question's only lexical token; k4 and the old version carry it
SPARSE_WEIGHTS = {"k4": {TOKEN: 2.0}, "u_old": {TOKEN: 5.0}}


class FakeHybridEmbedder:
    def embed_query(self, text: str) -> Embedding:
        return Embedding(dense=QUERY, sparse={TOKEN: 1.0})


@pytest.fixture
def store(settings: Settings):  # noqa: ANN201
    """The POINTS collection, with sparse weights that only k4 (and the old version) match;
    every query is recorded as (scheme, vector name) and must filter current chunks."""
    with open_client(settings) as client:
        ensure_collection(client, settings)
        client.upsert(
            settings.qdrant_collection,
            points=[
                models.PointStruct(
                    id=point_id(p.chunk_id),
                    vector={
                        DENSE: v,
                        SPARSE: sparse_query(SPARSE_WEIGHTS.get(p.chunk_id, {1: 1.0})),
                    },
                    payload=p.model_dump(exclude_none=True),
                )
                for p, v in POINTS
            ],
        )
        calls: list[tuple[str, str]] = []
        original = client.query_points

        def spy(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
            keys = {c.key: c.match.value for c in kwargs["query_filter"].must}
            assert keys["is_current"] is True
            calls.append((keys["scheme_id"], kwargs["using"]))
            return original(*args, **kwargs)

        client.query_points = spy
        client.calls = calls
        yield client


def test_hybrid_lifts_a_chunk_the_sparse_search_ranks_first(store, settings) -> None:  # noqa: ANN001
    hybrid = settings.model_copy(update={"retrieval_mode": "hybrid"})
    r = build_retriever(store, FakeHybridEmbedder(), hybrid, INDEXED)
    assert type(r) is HybridRetriever
    out = r.retrieve("PM Kisan installments")
    # dense alone ranks k4 last; it is the only sparse match, so RRF puts it first
    assert ids(out) == ["k4", "k1", "k2", "k3"]
    assert out.chunks[0].score == pytest.approx(1 / 64 + 1 / 61)
    assert store.calls == [("pm_kisan", DENSE), ("pm_kisan", SPARSE)]
    assert "u_old" not in ids(r.retrieve("PMAY-U income limits"))  # not current: never found


def test_hybrid_keeps_the_per_scheme_guarantee(store, settings) -> None:  # noqa: ANN001
    hybrid = settings.model_copy(update={"retrieval_mode": "hybrid"})
    out = build_retriever(store, FakeHybridEmbedder(), hybrid, INDEXED).retrieve(
        "Who is eligible for a house?"
    )
    assert len(out.chunks) == 8 and {c.scheme_id for c in out.chunks} == set(INDEXED)
    assert "k4" in ids(out)  # lifted into pm_kisan's top 3 by the sparse match
    assert sorted({s for s, _ in store.calls}) == INDEXED


def test_dense_mode_makes_only_dense_queries(store, settings) -> None:  # noqa: ANN001
    r = build_retriever(store, FakeHybridEmbedder(), settings, INDEXED)
    assert type(r) is DenseRetriever and r.reranker is None
    assert ids(r.retrieve("PM Kisan installments")) == ["k1", "k2", "k3", "k4"]
    assert store.calls == [("pm_kisan", DENSE)]


# ---------------------------------------------------------------- reranking


class FakeScorer:
    """Scores by a fixed preference per chunk id (read from the passage text); a passage
    with 'LONG' counts as longer than any limit."""

    PREFERENCE = {"k3": 9.0, "k1": 5.0, "u2": 8.0, "u1": 1.0, "g1": -5.0, "g2": -6.0, "g3": -7.0}

    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def score(self, question: str, passages: Sequence[str]) -> list[float]:
        self.batches.append(list(passages))
        return [self.PREFERENCE.get(p.split("|", 1)[0], 0.0) for p in passages]

    def pair_tokens(self, question: str, passage: str) -> int:
        return 10_000 if "LONG" in passage else 50


def tagged(points: list) -> list:
    """POINTS whose header starts with the chunk id, so FakeScorer can recognise them."""
    out = []
    for p, v in points:
        text = "LONG " + p.text if p.chunk_id == "k3" else p.text
        out.append((p.model_copy(update={"context_header": f"{p.chunk_id}|", "text": text}), v))
    return out


@pytest.fixture
def tagged_store(settings: Settings):  # noqa: ANN201
    with open_client(settings) as client:
        ensure_collection(client, settings)
        client.upsert(
            settings.qdrant_collection,
            points=[
                models.PointStruct(
                    id=point_id(p.chunk_id),
                    vector={DENSE: v, SPARSE: sparse_query({1: 1.0})},
                    payload=p.model_dump(exclude_none=True),
                )
                for p, v in tagged(POINTS)
            ],
        )
        yield client


def reranking(client, settings: Settings, scorer: FakeScorer, **update) -> DenseRetriever:  # noqa: ANN001, ANN003
    s = settings.model_copy(update={"retrieval_rerank": True, **update})
    return build_retriever(client, FakeQueryEmbedder(), s, INDEXED, Reranker(scorer, 1024))


def test_the_reranker_reorders_candidates_and_reports_truncation(tagged_store, settings) -> None:  # noqa: ANN001
    scorer = FakeScorer()
    r = reranking(tagged_store, settings, scorer)
    out = r.retrieve("PM Kisan installments")
    assert ids(out) == ["k3", "k1", "k2", "k4"]  # by the reranker's scores
    assert [c.score for c in out.chunks] == [9.0, 5.0, 0.0, 0.0]
    assert out.rerank.candidates == 4  # every current pm_kisan chunk (fewer than 20)
    assert out.rerank.truncated == ["k3"]
    # the passage is the embedded text: context header, blank line, body
    assert scorer.batches[0][0].startswith("k1|\n\n")


def test_reranking_scores_each_question_once(tagged_store, settings) -> None:  # noqa: ANN001
    scorer = FakeScorer()
    r = reranking(tagged_store, settings, scorer)
    first = r.retrieve("PM Kisan installments")
    longer = r.retrieve("PM Kisan installments", top_k=10)  # the metrics list
    assert len(scorer.batches) == 1 and r.reranker.scored == 4
    assert ids(first) == ids(longer)
    r.retrieve("PM-KISAN eligibility")  # a new question is scored again
    assert len(scorer.batches) == 2


def test_reranking_keeps_the_per_scheme_guarantee(tagged_store, settings) -> None:  # noqa: ANN001
    out = reranking(tagged_store, settings, FakeScorer(), retrieval_candidates_k=4).retrieve(
        "Who is eligible for a house?"
    )
    assert out.rerank.candidates == 4 + 4 + 3  # every scheme's candidates
    g = [c for c in out.chunks if c.scheme_id == "pmay_g"]
    assert g and g[0].guaranteed  # lowest reranker scores, still represented
    assert ids(out)[:3] == ["k3", "u2", "k1"]


def test_the_factory_ignores_a_reranker_unless_reranking_is_on(tagged_store, settings) -> None:  # noqa: ANN001
    r = build_retriever(
        tagged_store, FakeQueryEmbedder(), settings, INDEXED, Reranker(FakeScorer(), 1024)
    )
    assert r.reranker is None and r.retrieve("PM Kisan installments").rerank is None


def test_reranker_weights_come_from_the_pinned_revision_and_file_list(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:  # noqa: ANN001
    import huggingface_hub

    seen: dict = {}

    def fake_download(repo: str, **kwargs) -> str:  # noqa: ANN003
        seen.update(repo=repo, **kwargs)
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    assert fetch_reranker_weights(settings) == tmp_path
    assert seen == {
        "repo": "BAAI/bge-reranker-v2-m3",
        "revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        "allow_patterns": list(RERANKER_FILES),
    }
    assert "model.safetensors" in RERANKER_FILES and not any("onnx" in f for f in RERANKER_FILES)
