"""Citation integrity rules (§11): R1-R5, scheme rule S1/S2, labels, W1 warning."""

from app.models import RAGAnswer
from app.rag.citations import apply_labels, validate_answer
from tests.rag_fakes import answer_json, lookup_from, payload

U1, U2 = (
    payload("u1", "pmay_u"),
    payload("u2", "pmay_u", text="Test Scheme Alpha closes on Friday."),
)
G1 = payload("g1", "pmay_g", text="Test Scheme Beta lists three checks.")
VERSIONS = {"doc_urban": 1, "doc_gramin": 1, "doc_kisan": 1}


def check(raw: str, retrieved=("u1", "u2", "g1"), lookup=None, versions=None):  # noqa: ANN001, ANN201
    answer = RAGAnswer.model_validate_json(raw)
    return validate_answer(
        answer, set(retrieved), lookup or lookup_from(U1, U2, G1), versions or VERSIONS
    )


def rules(v) -> list[tuple[int, str]]:  # noqa: ANN001
    return [(f.sentence, f.rule) for f in v.failures]


def test_valid_answer_passes() -> None:
    v = check(answer_json(("Members get a blue card.", True, ["u1"])))
    assert v.valid and v.warnings == [] and v.sentence_schemes == {0: "pmay_u"}


def test_r1_factual_sentence_without_citation() -> None:
    v = check(answer_json(("Members get a blue card.", True, [])))
    assert rules(v) == [(0, "R1")]


def test_non_factual_sentence_without_citation_is_fine() -> None:
    v = check(
        answer_json(("Here is what the documents say.", False, []), ("Blue card.", True, ["u1"]))
    )
    assert v.valid


def test_r2_cited_chunk_does_not_exist() -> None:
    v = check(answer_json(("Blue card.", True, ["zz_made_up"])))
    assert (0, "R2") in rules(v)  # also R3: it cannot be in the retrieved set


def test_r3_cited_chunk_not_in_retrieved_set() -> None:
    v = check(answer_json(("Blue card.", True, ["u2"])), retrieved=("u1",))
    assert rules(v) == [(0, "R3")]


def test_r4_cited_chunk_not_current() -> None:
    stale = payload("u1", "pmay_u", is_current=False)
    v = check(answer_json(("Blue card.", True, ["u1"])), lookup=lookup_from(stale))
    assert rules(v) == [(0, "R4")]


def test_r5_cited_version_is_not_the_manifest_current_version() -> None:
    v = check(
        answer_json(("Blue card.", True, ["u1"])),
        versions={"doc_urban": 2, "doc_gramin": 1, "doc_kisan": 1},
    )
    assert rules(v) == [(0, "R5")]


def test_s1_one_sentence_citing_pmay_g_and_pmay_u_is_rejected() -> None:
    v = check(answer_json(("Both schemes give cards.", True, ["u1", "g1"])))
    assert rules(v) == [(0, "S1")]


def test_separate_labelled_sentences_per_scheme_are_accepted() -> None:
    raw = answer_json(
        ("PMAY-U: Members get a blue card.", True, ["u1"]),
        ("PMAY-G: There are three checks.", True, ["g1"]),
    )
    v = check(raw)
    assert v.valid
    answer = RAGAnswer.model_validate_json(raw)
    labelled, changes = apply_labels(
        answer.sentences, [v.sentence_schemes[0], v.sentence_schemes[1]]
    )
    assert changes == [] and labelled == answer.sentences


def test_unlabelled_multi_scheme_sentences_get_labels_from_citations() -> None:
    raw = answer_json(
        ("Members get a blue card.", True, ["u1"]),
        ("There are three checks.", True, ["g1"]),
        ("See the documents for details.", False, []),
    )
    v = check(raw)
    assert v.valid  # an unlabelled sentence is corrected, not rejected
    answer = RAGAnswer.model_validate_json(raw)
    labelled, changes = apply_labels(answer.sentences, [v.sentence_schemes[i] for i in range(3)])
    assert [s.text for s in labelled] == [
        "PMAY-U: Members get a blue card.",
        "PMAY-G: There are three checks.",
        "See the documents for details.",  # no citations: no scheme to derive
    ]
    assert [(c.sentence, c.scheme_id, c.action) for c in changes] == [
        (0, "pmay_u", "added"),
        (1, "pmay_g", "added"),
    ]


def test_single_scheme_answers_get_no_labels() -> None:
    raw = answer_json(("Blue card.", True, ["u1"]), ("Closes Friday.", True, ["u2"]))
    v = check(raw)
    answer = RAGAnswer.model_validate_json(raw)
    assert apply_labels(answer.sentences, ["pmay_u", "pmay_u"])[1] == [] and v.valid


def test_s2_model_label_conflicting_with_citations_is_rejected() -> None:
    v = check(answer_json(("PMAY-U: There are three checks.", True, ["g1"])))
    assert rules(v) == [(0, "S2")]
    v = check(answer_json(("PMAY-G and PMAY-U: three checks.", True, ["g1"])))
    assert rules(v) == [(0, "S2")]


def test_w1_numeric_non_factual_sentence_warns_but_stays_valid() -> None:
    raw = answer_json(
        ("Members get a blue card.", True, ["u1"]),
        ("The limit is ₹3 lakh for 50% of members.", False, []),
    )
    v = check(raw)
    assert v.valid
    assert [(w.sentence, w.code) for w in v.warnings] == [(1, "W1")]


def test_abstain_true_is_authoritative() -> None:
    v = check(answer_json(("Made up.", True, ["nope"]), abstain=True, reason="not covered"))
    assert v.valid and v.failures == []


def test_abstain_false_with_no_sentences_is_invalid() -> None:
    v = check(answer_json())
    assert rules(v) == [(-1, "EMPTY")]
