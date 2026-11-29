"""Rule file format, attribute registry, loading and the review lock."""

import copy
import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from app.eligibility import review
from app.eligibility.attributes import NORTH_EAST_STATES, REGISTRY, STATES, Attribute
from app.eligibility.loader import RulesError, load_rules
from app.eligibility.schema import MAX_DEPTH, OPS_BY_TYPE, Group, RuleFile

DOC = "pm_kisan_operational_guidelines"
HASH = "a" * 64
SOURCE = {
    "doc_id": DOC,
    "page": 2,
    "clause": "3",
    "markers": ["3."],
    "chunk_id": "0123456789abcdef",
    "quote": "a quote that is long enough",
}
LAND = "pm_kisan.owns_cultivable_land"
PENSION = "pm_kisan.highest_monthly_pension_inr"
NRI = "pm_kisan.nri"


def cond(leaf_id: str = "K1", field: str = LAND, op: str = "==", value: Any = True) -> dict:
    return {
        "id": leaf_id,
        "field": field,
        "op": op,
        "value": value,
        "text": "a rule",
        "sources": [SOURCE],
    }


def blocked(leaf_id: str = "K9", **extra: Any) -> dict:
    return {
        "id": leaf_id,
        "blocked": "silent",
        "text": "a blocked rule",
        "interpretation": "why",
        "sources": [SOURCE],
        **extra,
    }


def raw(rule: Any, **extra: Any) -> dict:
    return {
        "scheme_id": "pm_kisan",
        "coverage": "full",
        "documents": [{"doc_id": DOC, "version": 1, "content_hash": HASH}],
        "paths": [{"id": "main", "label": "PM-KISAN", "rule": rule}],
        **extra,
    }


def load(rule: Any, **extra: Any) -> RuleFile:
    return RuleFile.model_validate(raw(rule, **extra))


# ---------------------------------------------------------------- format


def test_a_valid_file_loads() -> None:
    rules = load({"all": [cond("K1"), {"not": {"any": [cond("K2"), blocked("K3")]}}]})
    assert [x.id for x in rules.all_leaves()] == ["K1", "K2", "K3"]


@pytest.mark.parametrize(
    "group",
    [
        {},
        {"all": []},
        {"any": []},
        {"all": [cond("K1")], "any": [cond("K2")]},
        {"all": [cond("K1")], "not": cond("K2")},
        {"none": [cond("K1")]},
        {"all": [cond("K1")], "note": "extra key"},
        "all",
        None,
    ],
)
def test_malformed_groups_are_refused(group: Any) -> None:
    with pytest.raises(ValidationError):
        load(group)


@pytest.mark.parametrize("group", [{"all": []}, {"any": []}])
def test_empty_groups_say_so(group: dict) -> None:
    with pytest.raises(ValidationError, match="cannot be empty"):
        load(group)


@pytest.mark.parametrize(
    "change",
    [
        {"field": "pm_kisan.nope"},
        {"field": "owns_cultivable_land"},
        {"field": "pmay_g.kcc_limit_inr", "op": ">=", "value": 1},  # another scheme
        {"op": "is"},
        {"op": "<"},  # not for bool
        {"op": "in", "value": [True]},
        {"value": "yes"},
        {"value": 1},
        {"value": None},
        {"id": "k1"},
        {"id": ""},
        {"text": ""},
        {"sources": []},
        {"sources": [{**SOURCE, "doc_id": "other_document"}]},
        {"sources": [{**SOURCE, "page": 0}]},
        {"sources": [{**SOURCE, "clause": ""}]},
        {"sources": [{**SOURCE, "quote": "short"}]},
        {"sources": [{**SOURCE, "chunk_id": "nope"}]},
        {"verified": True},  # review status is never taken from the file
    ],
)
def test_malformed_conditions_are_refused(change: dict) -> None:
    with pytest.raises(ValidationError):
        load({**cond(), **change})


@pytest.mark.parametrize(
    ("field", "op", "value"),
    [
        (PENSION, "in", [1]),
        (PENSION, ">=", "10000"),
        (PENSION, ">=", -1),
        (PENSION, ">=", True),
        (NRI, "==", "perhaps"),
        (NRI, "<", "no"),
        (NRI, "in", []),
        (NRI, "in", "no"),
        (NRI, "in", ["no", "no"]),
        (NRI, "in", ["no", "perhaps"]),
    ],
)
def test_values_must_fit_the_attribute(field: str, op: str, value: Any) -> None:
    with pytest.raises(ValidationError):
        load(cond("K1", field, op, value))


@pytest.mark.parametrize("missing", ["interpretation", "sources", "text"])
def test_blocked_leaves_must_explain_themselves(missing: str) -> None:
    leaf = blocked()
    del leaf[missing]
    with pytest.raises(ValidationError):
        load(leaf)


@pytest.mark.parametrize("kind", ["unclear", "", True])
def test_blocked_kind_is_checked(kind: Any) -> None:
    with pytest.raises(ValidationError):
        load(blocked(blocked=kind))


def test_blocked_when_is_type_checked() -> None:
    load(blocked(when={"field": NRI, "op": "==", "value": "no"}))
    with pytest.raises(ValidationError):
        load(blocked(when={"field": NRI, "op": "==", "value": "perhaps"}))
    with pytest.raises(ValidationError):
        load(blocked(when={"field": "pmay_g.kcc_limit_inr", "op": ">", "value": 1}))


def test_duplicate_ids_are_refused() -> None:
    with pytest.raises(ValidationError, match="duplicate ids"):
        load({"all": [cond("K1"), cond("K1")]})
    with pytest.raises(ValidationError, match="duplicate ids"):
        load(cond("K1"), common=cond("K1"))
    with pytest.raises(ValidationError, match="duplicate path"):
        load(
            cond("K1"),
            paths=[
                {"id": "main", "label": "A", "rule": cond("K1")},
                {"id": "main", "label": "B", "rule": cond("K2")},
            ],
        )


def nest(levels: int) -> dict:
    node: dict = cond()
    for _ in range(levels - 1):
        node = {"not": node}
    return node


def test_depth_limit_counts_the_common_group() -> None:
    load(nest(MAX_DEPTH))
    with pytest.raises(ValidationError, match="levels deep"):
        load(nest(MAX_DEPTH + 1))
    with pytest.raises(ValidationError, match="levels deep"):
        load(nest(MAX_DEPTH), common=cond("K2"))


@pytest.mark.parametrize(
    "rule",
    [
        {"not": cond("K1")},
        {"all": [{"not": cond("K1")}]},
        {"all": [cond("K1"), blocked("K2", when={"field": NRI, "op": "==", "value": "no"})]},
        {"any": [cond("K1"), blocked("K2")]},
        {"all": [cond("K1"), {"any": [cond("K2"), blocked("K3")]}]},
        cond("K1"),
        {"not": blocked("K1")},
    ],
)
def test_exclusions_only_files_must_be_unable_to_say_eligible(rule: dict) -> None:
    load(rule)  # fine with full coverage
    with pytest.raises(ValidationError, match="exclusions_only"):
        load(rule, coverage="exclusions_only")


def test_exclusions_only_accepts_an_unconditional_blocked_leaf() -> None:
    load({"all": [{"not": cond("K1")}, blocked("K2")]}, coverage="exclusions_only")


def test_files_are_immutable() -> None:
    rules = load(cond())
    with pytest.raises(ValidationError):
        rules.paths[0].rule.value = False


def test_tree_joins_common_and_path() -> None:
    rules = load(cond("K1"), common=cond("K2"))
    tree = rules.tree(rules.paths[0])
    assert isinstance(tree, Group) and [x.id for x in tree.children] == ["K2", "K1"]


# ---------------------------------------------------------------- registry


def test_registry_is_consistent() -> None:
    for name, a in REGISTRY.items():
        assert name == a.name and a.type in OPS_BY_TYPE
        assert a.question.endswith(("?", ".", ")")) and a.covers
        assert a.scheme in (None, "pm_kisan", "pmay_u", "pmay_g")
        assert (a.type == "enum") == bool(a.options)
        assert len(set(a.values)) == len(a.values)
        assert (a.type == "number") == bool(a.unit)
        if a.at_most:
            other = REGISTRY[a.at_most]
            assert other.type == "number" and other.scheme == a.scheme and not other.at_most


def test_only_the_state_is_shared() -> None:
    assert [n for n, a in REGISTRY.items() if a.scheme is None] == ["state"]


def test_states() -> None:
    assert len(STATES) == len(set(STATES)) == 36  # 28 States and 8 Union Territories
    assert len(NORTH_EAST_STATES) == 8 and set(NORTH_EAST_STATES) < set(STATES)
    assert list(STATES) == sorted(STATES)


def test_parse_canonical_types() -> None:
    assert REGISTRY[LAND].parse(True) is True
    assert REGISTRY[PENSION].parse(10000) == Decimal(10000)
    assert REGISTRY[PENSION].parse(2.5) == Decimal("2.5")
    assert REGISTRY[NRI].parse("no") == "no"
    rooms = REGISTRY["pmay_g.rooms_all"]
    assert rooms.parse(2) == rooms.parse(2.0) == Decimal(2)
    with pytest.raises(ValueError, match="whole"):
        rooms.parse(2.5)


# ---------------------------------------------------------------- loading


def write_data(tmp_path: Path, rules: dict, **manifest: str) -> Path:
    row = {
        "doc_id": DOC,
        "scheme_id": "pm_kisan",
        "document_title": "T",
        "version": "1",
        "source_url": "https://example.gov.in/a.pdf",
        "downloaded_at": "2026-11-03",
        "content_hash": HASH,
        "effective_from": "",
        "effective_until": "",
        **manifest,
    }
    (tmp_path / "rules").mkdir(exist_ok=True)
    lines = [",".join(row), ",".join(row.values())]
    (tmp_path / "manifest.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (tmp_path / "sources.csv").write_text(
        "doc_id,scheme_id,document_title,source_url,doc_type,expect_tables,ocr,status,notes,"
        "staleness_notice\n"
        f"{DOC},pm_kisan,T,https://example.gov.in/a.pdf,guideline,false,false,approved,n,Old.\n"
        "other_doc,pm_kisan,T,https://example.gov.in/b.pdf,faq,false,false,hold,n,Other.\n",
        encoding="utf-8",
    )
    path = tmp_path / "rules" / "pm_kisan.json"
    path.write_text(json.dumps(rules), encoding="utf-8")
    return tmp_path


def test_load_rules(tmp_path: Path) -> None:
    book = load_rules("pm_kisan", write_data(tmp_path, raw(cond())))
    assert book.rules.scheme_id == "pm_kisan"
    assert book.notices == ("Old.",)  # only of the documents the rules use
    assert book.reviewed == frozenset()  # nothing is reviewed by default


@pytest.mark.parametrize(
    ("manifest", "message"),
    [
        ({"doc_id": "another_doc"}, "is not indexed"),
        ({"scheme_id": "pmay_g"}, "is pmay_g"),
        ({"version": "2"}, "has changed"),
        ({"content_hash": "b" * 64}, "has changed"),
    ],
)
def test_rules_must_match_the_indexed_document(
    tmp_path: Path, manifest: dict, message: str
) -> None:
    data = write_data(tmp_path, raw(cond()), **manifest)
    with pytest.raises(RulesError, match=message):
        load_rules("pm_kisan", data)


def test_invalid_files_are_refused_on_load(tmp_path: Path) -> None:
    data = write_data(tmp_path, raw(cond(op="is")))
    with pytest.raises(RulesError, match="pm_kisan.json"):
        load_rules("pm_kisan", data)
    (data / "rules" / "pm_kisan.json").write_text("{", encoding="utf-8")
    with pytest.raises(RulesError):
        load_rules("pm_kisan", data)
    with pytest.raises(RulesError, match="no rules"):
        load_rules("pmay_u", data)


def test_file_name_must_match_the_scheme(tmp_path: Path) -> None:
    data = write_data(tmp_path, raw(cond()))
    (data / "rules" / "pm_kisan.json").rename(data / "rules" / "pmay_u.json")
    with pytest.raises(RulesError, match="scheme_id is pm_kisan"):
        load_rules("pmay_u", data)


# ---------------------------------------------------------------- review lock

RULE = {"all": [cond("K1"), {"any": [cond("K2", NRI, "==", "no"), blocked("K3")]}]}


def approved(rules: RuleFile, *rejected: str) -> review.SchemeReview:
    return review.approve(rules, reviewed_on=date(2026, 1, 2), except_ids=frozenset(rejected))


def test_approved_leaves_are_reviewed() -> None:
    rules = load(RULE)
    assert review.reviewed_ids(rules, None) == frozenset()
    assert review.reviewed_ids(rules, approved(rules)) == {"K1", "K2", "K3"}
    assert review.reviewed_ids(rules, approved(rules, "K2")) == {"K1", "K3"}


@pytest.mark.parametrize(
    "change",
    [
        {"value": False},
        {"text": "another rule"},
        {"interpretation": "now read differently"},
        {"sources": [{**SOURCE, "page": 3}]},
        {"sources": [{**SOURCE, "clause": "4"}]},
        {"sources": [{**SOURCE, "quote": "a different quote, also long"}]},
        {"field": "pm_kisan.name_in_land_records"},
    ],
)
def test_changing_a_leaf_undoes_its_review(change: dict) -> None:
    record = approved(load(RULE))
    rule = copy.deepcopy(RULE)
    rule["all"][0] = {**rule["all"][0], **change}
    assert review.reviewed_ids(load(rule), record) == {"K2", "K3"}


@pytest.mark.parametrize(
    "rule",
    [
        {"any": RULE["all"]},
        {"all": [RULE["all"][0], {"all": RULE["all"][1]["any"]}]},
        {"not": RULE},
        {"all": [{"not": RULE["all"][0]}, RULE["all"][1]]},
        {"all": RULE["all"][:1]},
        {"all": [*RULE["all"], cond("K4")]},
    ],
)
def test_changing_the_structure_undoes_the_whole_path(rule: dict) -> None:
    record = approved(load(RULE))
    assert review.reviewed_ids(load(rule), record) == frozenset()


def test_changing_the_coverage_undoes_the_review() -> None:
    rule = {"all": [{"not": cond("K1")}, blocked("K2")]}
    record = approved(load(rule, coverage="exclusions_only"))
    assert review.reviewed_ids(load(rule), record) == frozenset()


def test_changing_an_attribute_definition_undoes_the_review(monkeypatch) -> None:
    rules = load(RULE)
    record = approved(rules)
    old = REGISTRY[LAND]
    changed = Attribute(old.name, old.type, old.covers, "Does your family rent land?")
    monkeypatch.setitem(REGISTRY, LAND, changed)
    assert review.reviewed_ids(rules, record) == {"K2", "K3"}


def test_a_common_leaf_needs_every_path_unchanged() -> None:
    def two(second: dict) -> RuleFile:
        return load(
            cond("K1"),
            common=cond("K2"),
            paths=[
                {"id": "one", "label": "One", "rule": cond("K1")},
                {"id": "two", "label": "Two", "rule": second},
            ],
        )

    record = approved(two(cond("K3")))
    assert review.reviewed_ids(two({"not": cond("K3")}), record) == {"K1"}


def test_reviews_round_trip_through_the_file(tmp_path: Path) -> None:
    data = write_data(tmp_path, raw(RULE))
    record = approved(load(RULE))
    text = json.dumps({"pm_kisan": record.model_dump(mode="json")})
    (data / "rules" / "reviews.json").write_text(text, encoding="utf-8")
    assert load_rules("pm_kisan", data).reviewed == {"K1", "K2", "K3"}
    assert review.load_reviews(tmp_path / "absent.json") == {}
