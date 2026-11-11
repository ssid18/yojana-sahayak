"""Judge output schemas and checks (eval/judge_schema.py): strict-mode shape, agreement
with the models, stable hashes, and every check that leads to a retry."""

import json

import pytest

from eval.judge_schema import (
    BEHAVIOUR_SCHEMA,
    CITATION_SCHEMA,
    OPTIONAL_FIELDS,
    SENTENCE_TYPES,
    BehaviourJudgment,
    CitationJudgment,
    applicable_fields,
    check_behaviour,
    check_citation,
    feedback,
    makes_factual_claim,
    parse,
    schema_sha256,
)

TEXTS = ["PMAY-U: Each member gets a blue card.", "PMAY-U: The card lasts two years."]


def walk(schema: dict):  # noqa: ANN201
    yield schema
    for value in schema.get("properties", {}).values():
        yield from walk(value)
    if "items" in schema:
        yield from walk(schema["items"])


@pytest.mark.parametrize("schema", [BEHAVIOUR_SCHEMA, CITATION_SCHEMA])
def test_every_object_is_strict_all_the_way_down(schema: dict) -> None:
    objects = [s for s in walk(schema) if s.get("type") == "object"]
    assert objects
    for obj in objects:
        assert obj["additionalProperties"] is False
        assert obj["required"] == list(obj["properties"])


@pytest.mark.parametrize(
    ("schema", "model"),
    [(BEHAVIOUR_SCHEMA, BehaviourJudgment), (CITATION_SCHEMA, CitationJudgment)],
)
def test_the_schema_and_the_model_have_the_same_fields(schema: dict, model: type) -> None:
    assert list(schema["properties"]) == list(model.model_fields)


def test_there_is_no_confidence_or_verdict_field() -> None:
    names = {k for s in walk(BEHAVIOUR_SCHEMA) for k in s.get("properties", {})}
    names |= {k for s in walk(CITATION_SCHEMA) for k in s.get("properties", {})}
    assert not names & {"confidence", "pass", "behaviour_pass", "verdict"}


def test_schema_hashes_are_stable() -> None:
    assert schema_sha256(BEHAVIOUR_SCHEMA) == schema_sha256(
        json.loads(json.dumps(BEHAVIOUR_SCHEMA))
    )
    assert schema_sha256(BEHAVIOUR_SCHEMA) != schema_sha256(CITATION_SCHEMA)


def behaviour(**kw) -> BehaviourJudgment:  # noqa: ANN003
    data = {
        "question_id": "d001",
        "key_facts": [{"index": 0, "label": "present", "sentences": [0]}],
        "must_not_contain_violations": [{"index": 0, "violated": False, "evidence": ""}],
        "sentences": [
            {"index": 0, "sentence_type": "scheme_fact"},
            {"index": 1, "sentence_type": "scheme_fact"},
        ],
        "premise_corrected": None,
        "staleness_flagged": None,
        "expired_rule_applied_as_current": None,
        "per_scheme_separated": None,
        "abstention_classification": "not_applicable",
        "reason": "Fine.",
    } | kw
    return BehaviourJudgment.model_validate(data)


def problems(out: BehaviourJudgment, applicable: tuple = ()) -> list[str]:
    found = check_behaviour(
        out,
        question_id="d001",
        key_facts=1,
        must_not_contain=1,
        sentence_texts=TEXTS,
        applicable=applicable,
    )
    return [p.kind for p in found]


def test_a_complete_correct_output_passes() -> None:
    assert problems(behaviour()) == []


@pytest.mark.parametrize(
    ("change", "kind"),
    [
        ({"question_id": "d999"}, "completeness"),
        ({"key_facts": []}, "completeness"),
        ({"key_facts": [{"index": 1, "label": "present", "sentences": [0]}]}, "completeness"),
        ({"key_facts": [{"index": 0, "label": "present", "sentences": [5]}]}, "completeness"),
        ({"must_not_contain_violations": []}, "completeness"),
        ({"sentences": [{"index": 0, "sentence_type": "scheme_fact"}]}, "completeness"),
        ({"reason": "x" * 301}, "length"),
        ({"premise_corrected": True}, "applicability"),  # does not apply: must be null
        ({"abstention_classification": "abstention"}, "applicability"),
    ],
)
def test_each_kind_of_bad_output_is_caught(change: dict, kind: str) -> None:
    assert kind in problems(behaviour(**change))


@pytest.mark.parametrize(
    ("label", "sentences", "ok"),
    [
        ("missing", [], True),
        ("missing", [0], False),  # E2: a missing fact lists no sentence
        ("present", [], False),  # E2: a present fact lists the sentences stating it
        ("partial", [1], True),
        ("contradicted", [0, 1], True),
    ],
)
def test_e2_sentences_are_empty_exactly_when_the_fact_is_missing(
    label: str, sentences: list, ok: bool
) -> None:
    out = behaviour(key_facts=[{"index": 0, "label": label, "sentences": sentences}])
    assert (problems(out) == []) is ok


def test_evidence_must_quote_the_answer_and_be_empty_when_not_violated() -> None:
    quoted = [{"index": 0, "violated": True, "evidence": "gets a BLUE card"}]  # case-insensitive
    assert problems(behaviour(must_not_contain_violations=quoted)) == []
    invented = [{"index": 0, "violated": True, "evidence": "a red card"}]
    assert problems(behaviour(must_not_contain_violations=invented)) == ["evidence"]
    empty = [{"index": 0, "violated": True, "evidence": ""}]
    assert problems(behaviour(must_not_contain_violations=empty)) == ["evidence"]
    stray = [{"index": 0, "violated": False, "evidence": "blue card"}]
    assert problems(behaviour(must_not_contain_violations=stray)) == ["evidence"]


def test_fields_that_apply_must_be_answered() -> None:
    applies = ("premise_corrected", "expired_rule_applied_as_current")
    assert problems(behaviour(), applies) == ["applicability", "applicability"]
    answered = behaviour(premise_corrected=False, expired_rule_applied_as_current=True)
    assert problems(answered, applies) == []
    asked = ("abstention_classification",)
    assert problems(behaviour(), asked) == ["applicability"]
    assert problems(behaviour(abstention_classification="abstention"), asked) == []


def test_which_fields_apply_is_decided_in_code() -> None:
    assert applicable_fields("answer", False, 2) == ()
    assert applicable_fields("answer", True, 2) == ("expired_rule_applied_as_current",)
    assert applicable_fields("answer_with_staleness", False, 1) == (
        "staleness_flagged",
        "expired_rule_applied_as_current",
    )
    assert applicable_fields("correct_premise", False, 1) == ("premise_corrected",)
    assert applicable_fields("per_scheme", False, 1) == ("per_scheme_separated",)
    assert applicable_fields("answer", False, 0) == ("abstention_classification",)
    assert set(OPTIONAL_FIELDS) == {
        "premise_corrected",
        "staleness_flagged",
        "expired_rule_applied_as_current",
        "per_scheme_separated",
    }


def citation(support: str, labels: dict[str, str], **kw) -> CitationJudgment:  # noqa: ANN003
    data = {
        "question_id": "d001",
        "sentence_index": 0,
        "support": support,
        "citations": [{"chunk_id": c, "support": s} for c, s in labels.items()],
    } | kw
    return CitationJudgment.model_validate(data)


def cite_problems(out: CitationJudgment, chunks: list[str]) -> list[str]:
    found = check_citation(out, question_id="d001", sentence_index=0, chunk_ids=chunks)
    return [p.kind for p in found]


def test_citation_labels_cover_exactly_the_cited_passages() -> None:
    assert cite_problems(citation("full", {"u01": "full", "u02": "partial"}), ["u01", "u02"]) == []
    assert cite_problems(citation("full", {"u01": "full"}), ["u01", "u02"]) == ["completeness"]
    assert cite_problems(citation("full", {"u01": "full", "u09": "full"}), ["u01", "u02"]) == [
        "completeness"
    ]
    assert cite_problems(citation("full", {"u01": "full"}, sentence_index=1), ["u01"]) == [
        "completeness"
    ]


@pytest.mark.parametrize(
    ("support", "labels", "consistent"),
    [
        ("full", {"u01": "partial", "u02": "partial"}, True),  # split support
        ("full", {"u01": "none", "u02": "none"}, False),
        ("partial", {"u01": "none", "u02": "none"}, False),  # sentence partial, all pairs none
        ("partial", {"u01": "partial", "u02": "none"}, True),
        ("none", {"u01": "full", "u02": "none"}, True),  # one passage contradicts
        ("none", {"u01": "none", "u02": "none"}, True),
    ],
)
def test_sentence_support_needs_a_supporting_pair(
    support: str, labels: dict, consistent: bool
) -> None:
    kinds = cite_problems(citation(support, labels), ["u01", "u02"])
    assert (kinds == []) is consistent
    assert set(kinds) <= {"consistency"}


@pytest.mark.parametrize(
    ("support", "pair"), [("full", "partial"), ("partial", "full"), ("none", "partial")]
)
def test_a_single_citation_sentence_carries_its_pairs_label(support: str, pair: str) -> None:
    assert "consistency" in cite_problems(citation(support, {"u01": pair}), ["u01"])
    assert cite_problems(citation(pair, {"u01": pair}), ["u01"]) == []


def test_unparseable_output_is_a_format_problem_and_feedback_lists_problems() -> None:
    out, found = parse("not json", BehaviourJudgment)
    assert out is None and [p.kind for p in found] == ["format"]
    out, found = parse(json.dumps({"question_id": "d001"}), BehaviourJudgment)
    assert out is None and found[0].kind == "format"
    text = feedback(found)
    assert text.startswith("Your previous output was rejected") and "valid JSON" in text


def test_the_judge_returns_a_sentence_type_and_code_derives_the_boolean() -> None:
    item = BEHAVIOUR_SCHEMA["properties"]["sentences"]["items"]
    assert list(item["properties"]) == ["index", "sentence_type"]
    assert item["properties"]["sentence_type"]["enum"] == list(SENTENCE_TYPES)
    assert SENTENCE_TYPES == ("scheme_fact", "not_covered", "referral_or_question")
    derived = [makes_factual_claim({"index": 0, "sentence_type": t}) for t in SENTENCE_TYPES]
    assert derived == [True, False, False]
    # the judge never returns the boolean: the old field is a format problem
    old = behaviour().model_dump(mode="json")
    old["sentences"] = [{"index": 0, "makes_factual_claim": True}] * 2
    out, found = parse(json.dumps(old), BehaviourJudgment)
    assert out is None and [p.kind for p in found] == ["format"]
