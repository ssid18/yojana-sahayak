"""Dense retrieval: scope, is_current filter, per-scheme retrieval + merge (temp Qdrant,
fake vectors; no model)."""

import math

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
