"""Three-valued engine: truth tables, unknown propagation, follow-up questions."""

import itertools
import random
from decimal import Decimal
from typing import Any

import pytest

from app.eligibility.engine import (
    CLOSING,
    AnswerError,
    Outcome,
    Tri,
    Verdict,
    Why,
    all_of,
    any_of,
    assess,
    not_,
)
from app.eligibility.schema import RuleFile

T, F, U = Tri.TRUE, Tri.FALSE, Tri.UNKNOWN
DOC = "pm_kisan_operational_guidelines"
SOURCE = {
    "doc_id": DOC,
    "page": 2,
    "clause": "3",
    "markers": ["3."],
    "chunk_id": "0123456789abcdef",
    "quote": "a quote that is long enough",
}
# Attributes used as plain variables. B* are bool, E is an enum, N a number.
B = [
    "pm_kisan.owns_cultivable_land",
    "pm_kisan.name_in_land_records",
    "pm_kisan.institutional_land",
    "pm_kisan.constitutional_post",
    "pm_kisan.political_office",
    "pm_kisan.income_tax_last_ay",
]
E = "pm_kisan.nri"
N = "pm_kisan.govt_pension_inr"
DOMAIN: dict[str, list[Any]] = {
    **{b: [True, False] for b in B},
    E: ["no", "existing_beneficiary", "new_applicant"],
    N: [0, 9999, 10000, 10001, 20000, 20001],
}


class Ids:
    def __init__(self) -> None:
        self.n = 0

    def next(self) -> str:
        self.n += 1
        return f"K{self.n}"


def cond(ids: Ids, field: str, op: str = "==", value: Any = True, **extra: Any) -> dict:
    return {
        "id": ids.next(),
        "field": field,
        "op": op,
        "value": value,
        "text": "a rule",
        "sources": [SOURCE],
        **extra,
    }


def blocked(ids: Ids, when: tuple[str, str, Any] | None = None) -> dict:
    leaf = {
        "id": ids.next(),
        "blocked": "silent",
        "text": "a blocked rule",
        "interpretation": "why",
        "sources": [SOURCE],
    }
    if when:
        leaf["when"] = dict(zip(("field", "op", "value"), when, strict=True))
    return leaf


def rules(rule: dict, **extra: Any) -> RuleFile:
    return RuleFile.model_validate(
        {
            "scheme_id": "pm_kisan",
            "coverage": "full",
            "documents": [{"doc_id": DOC, "version": 1, "content_hash": "0" * 64}],
            "paths": [{"id": "main", "label": "PM-KISAN", "rule": rule}],
            **extra,
        }
    )


def everything(rule_file: RuleFile) -> frozenset[str]:
    return frozenset(x.id for x in rule_file.all_leaves())


def run(rule_file: RuleFile, answers: dict, reviewed: frozenset[str] | None = None):
    ids = everything(rule_file) if reviewed is None else reviewed
    return assess(rule_file, answers, reviewed=ids).paths[0]


def verdict(rule_file: RuleFile, answers: dict) -> Verdict:
    return run(rule_file, answers).verdict


YES, NO, MAYBE = Verdict.LIKELY_ELIGIBLE, Verdict.LIKELY_NOT_ELIGIBLE, Verdict.UNKNOWN
AS_VERDICT = {T: YES, F: NO, U: MAYBE}
AS_ANSWER = {T: True, F: False}


# ---------------------------------------------------------------- truth tables


@pytest.mark.parametrize(
    ("a", "b", "both", "either"),
    [
        (T, T, T, T),
        (T, F, F, T),
        (T, U, U, T),
        (F, T, F, T),
        (F, F, F, F),
        (F, U, F, U),
        (U, T, U, T),
        (U, F, F, U),
        (U, U, U, U),
    ],
)
def test_two_operand_truth_tables(a: Tri, b: Tri, both: Tri, either: Tri) -> None:
    assert all_of([a, b]) is both
    assert any_of([a, b]) is either


@pytest.mark.parametrize("values", list(itertools.product((T, F, U), repeat=3)))
def test_three_operand_truth_tables(values: tuple[Tri, ...]) -> None:
    assert all_of(values) is (F if F in values else U if U in values else T)
    assert any_of(values) is (T if T in values else U if U in values else F)
    # De Morgan holds in Kleene logic
    assert not_(all_of(values)) is any_of(map(not_, values))
    assert not_(any_of(values)) is all_of(map(not_, values))


def test_not_keeps_unknown() -> None:
    assert (not_(T), not_(F), not_(U)) == (F, T, U)


def test_tri_is_never_used_as_a_bool() -> None:
    with pytest.raises(TypeError):
        bool(U)


@pytest.mark.parametrize("values", list(itertools.product((T, F, U), repeat=2)))
@pytest.mark.parametrize("kind", ["all", "any"])
def test_groups_evaluate_like_the_tables(kind: str, values: tuple[Tri, ...]) -> None:
    ids = Ids()
    rule_file = rules({kind: [cond(ids, B[0]), cond(ids, B[1])]})
    answers = {field: AS_ANSWER[v] for field, v in zip(B, values, strict=False) if v is not U}
    expected = {"all": all_of, "any": any_of}[kind](values)
    assert verdict(rule_file, answers) is AS_VERDICT[expected]


# ---------------------------------------------------------------- nested unknowns


def nested() -> RuleFile:
    """all[ B0, not any[ B2, all[ B3, any[ B4, B5 ] ] ] ]"""
    ids = Ids()
    inner = {"any": [cond(ids, B[4]), cond(ids, B[5])]}
    exclusions = {"any": [cond(ids, B[2]), {"all": [cond(ids, B[3]), inner]}]}
    return rules({"all": [cond(ids, B[0]), {"not": exclusions}]})


@pytest.mark.parametrize(
    ("answers", "expected"),
    [
        ({}, MAYBE),
        ({B[0]: False}, NO),  # one FALSE decides an `all` whatever else is unknown
        ({B[0]: True}, MAYBE),
        ({B[2]: True}, NO),  # an exclusion decides through `not any`
        ({B[0]: True, B[2]: False}, MAYBE),
        ({B[0]: True, B[2]: False, B[3]: False}, YES),  # B4, B5 no longer matter
        ({B[0]: True, B[2]: False, B[3]: True}, MAYBE),
        ({B[0]: True, B[2]: False, B[3]: True, B[4]: False}, MAYBE),
        ({B[0]: True, B[2]: False, B[3]: True, B[4]: False, B[5]: False}, YES),
        ({B[0]: True, B[2]: False, B[3]: True, B[5]: True}, NO),  # B4 unknown, B5 decides
        ({B[3]: True, B[4]: True}, NO),
        ({B[2]: False, B[3]: False}, MAYBE),  # only B0 missing
        ({B[2]: False, B[4]: False, B[5]: False, B[0]: True}, YES),  # B3 unknown, harmless
    ],
)
def test_unknown_through_nested_groups(answers: dict, expected: Verdict) -> None:
    assert verdict(nested(), answers) is expected


def test_double_not() -> None:
    ids = Ids()
    rule_file = rules({"not": {"not": cond(ids, B[0])}})
    assert verdict(rule_file, {}) is MAYBE
    assert verdict(rule_file, {B[0]: True}) is YES
    assert verdict(rule_file, {B[0]: False}) is NO


# ---------------------------------------------------------------- comparisons


@pytest.mark.parametrize(
    ("op", "below", "at", "above"),
    [
        ("<", YES, NO, NO),
        ("<=", YES, YES, NO),
        (">", NO, NO, YES),
        (">=", NO, YES, YES),
        ("==", NO, YES, NO),
        ("!=", YES, NO, YES),
    ],
)
def test_number_operators(op: str, below: Verdict, at: Verdict, above: Verdict) -> None:
    rule_file = rules(cond(Ids(), N, op, 10000))
    got = [verdict(rule_file, {N: v}) for v in (9999, 10000, 10001)]
    assert got == [below, at, above]
    assert verdict(rule_file, {}) is MAYBE


@pytest.mark.parametrize(
    ("op", "value", "expected"),
    [
        ("==", "no", [YES, NO, NO]),
        ("!=", "no", [NO, YES, YES]),
        ("in", ["no", "new_applicant"], [YES, NO, YES]),
        ("not_in", ["no", "new_applicant"], [NO, YES, NO]),
    ],
)
def test_enum_operators(op: str, value: Any, expected: list[Verdict]) -> None:
    rule_file = rules(cond(Ids(), E, op, value))
    assert [verdict(rule_file, {E: v}) for v in DOMAIN[E]] == expected


def test_decimal_boundaries_are_exact() -> None:
    rule_file = rules(cond(Ids(), N, ">=", 0.3))
    assert verdict(rule_file, {N: 0.1 + 0.2}) is YES  # 0.30000000000000004 as a float
    assert verdict(rule_file, {N: 0.3}) is YES
    assert verdict(rule_file, {N: Decimal("0.29999")}) is NO


# ---------------------------------------------------------------- blocked leaves


def test_blocked_without_when_is_always_unknown() -> None:
    ids = Ids()
    rule_file = rules({"all": [cond(ids, B[0]), blocked(ids)]})
    assert verdict(rule_file, {B[0]: True}) is MAYBE
    assert verdict(rule_file, {B[0]: False}) is NO  # another leaf may still decide
    assert verdict(rules(blocked(Ids())), {}) is MAYBE
    assert verdict(rules({"not": blocked(Ids())}), {}) is MAYBE


@pytest.mark.parametrize(
    ("answer", "expected"), [("no", NO), ("new_applicant", MAYBE), (None, MAYBE)]
)
def test_blocked_with_when(answer: str | None, expected: Verdict) -> None:
    rule_file = rules(blocked(Ids(), (E, "==", "new_applicant")))
    assert verdict(rule_file, {} if answer is None else {E: answer}) is expected


def test_blocked_holds_a_requirement_open() -> None:
    """any[ condition, blocked when X ]: X turns "not eligible" into "unknown"."""
    ids = Ids()
    rule_file = rules({"any": [cond(ids, B[0]), blocked(ids, (E, "==", "new_applicant"))]})
    assert verdict(rule_file, {B[0]: True, E: "new_applicant"}) is YES
    assert verdict(rule_file, {B[0]: False, E: "new_applicant"}) is MAYBE
    assert verdict(rule_file, {B[0]: False, E: "no"}) is NO
    assert verdict(rule_file, {B[0]: False}) is MAYBE


def test_blocked_exclusion_never_excludes() -> None:
    ids = Ids()
    rule_file = rules({"not": {"any": [blocked(ids, (E, "==", "new_applicant"))]}})
    assert verdict(rule_file, {E: "new_applicant"}) is MAYBE
    assert verdict(rule_file, {E: "no"}) is YES


# ---------------------------------------------------------------- review


def test_unreviewed_leaves_are_unknown() -> None:
    ids = Ids()
    rule_file = rules({"all": [cond(ids, B[0]), cond(ids, B[1])]})
    answers = {B[0]: True, B[1]: False}
    assert run(rule_file, answers).verdict is NO
    nothing = run(rule_file, answers, frozenset())
    assert nothing.verdict is MAYBE and nothing.ask == ()
    assert {x.why for x in nothing.leaves} == {Why.UNREVIEWED}
    # a reviewed leaf still decides on its own
    assert run(rule_file, answers, frozenset({"K2"})).verdict is NO
    assert run(rule_file, answers, frozenset({"K1"})).verdict is MAYBE


# ---------------------------------------------------------------- results


def test_result_reports_every_leaf_with_reason_and_source() -> None:
    ids = Ids()
    rule_file = rules(
        {
            "all": [
                cond(ids, B[0]),
                cond(ids, B[1], interpretation="read this way"),
                cond(ids, B[2]),
                cond(ids, B[3]),
                blocked(ids, (E, "==", "new_applicant")),
            ]
        }
    )
    result = run(rule_file, {B[0]: True, B[1]: True, B[2]: None, E: "new_applicant"})
    assert [(x.id, x.value, x.why) for x in result.leaves] == [
        ("K1", T, None),
        ("K2", T, None),
        ("K3", U, Why.CANNOT_SAY),
        ("K4", U, Why.NOT_ANSWERED),
        ("K5", U, Why.UNSETTLED),
    ]
    assert result.leaves[1].note == "read this way"
    assert all(x.sources[0].clause == "3" and x.sources[0].page == 2 for x in result.leaves)


def test_deciding_leaves() -> None:
    rule_file = nested()  # K1 B4, K2 B5, K3 B2, K4 B3, K5 B0 (order of creation)
    by_field = {x.field: x.id for x in rule_file.all_leaves()}
    result = run(rule_file, {B[0]: True, B[2]: True, B[3]: True, B[5]: True})
    assert result.verdict is NO
    assert set(result.deciding) == {by_field[B[2]], by_field[B[3]], by_field[B[5]]}
    assert run(rule_file, {B[0]: False}).deciding == (by_field[B[0]],)
    assert run(rule_file, {}).deciding == ()


def test_holding_open_names_only_the_leaves_that_matter() -> None:
    ids = Ids()
    # K2 and K4 are unknown too, but K1 settles the first group and K3 the second
    rule_file = rules(
        {
            "all": [
                {"any": [cond(ids, B[0]), cond(ids, B[1])]},
                {"not": {"all": [cond(ids, B[2]), cond(ids, B[3])]}},
                cond(ids, B[4]),
                {"not": {"any": [blocked(ids, (E, "==", "new_applicant")), cond(ids, B[5])]}},
            ]
        }
    )
    answers = {B[0]: True, B[2]: False, E: "new_applicant", B[5]: False}
    result = run(rule_file, answers)
    assert result.verdict is MAYBE and result.holding_open == ("K5", "K6")
    assert run(rule_file, {**answers, B[4]: True}).holding_open == ("K6",)
    assert run(rule_file, {**answers, B[4]: False}).holding_open == ()
    done = run(rule_file, {**answers, B[4]: True, E: "no"})
    assert done.verdict is YES and done.holding_open == () and done.deciding == ()


def test_outcome_is_about_the_person_not_the_wording_of_the_rule() -> None:
    ids = Ids()
    rule_file = rules(
        {
            "all": [
                cond(ids, B[0]),
                {"not": {"any": [cond(ids, B[1]), blocked(ids, (E, "==", "new_applicant"))]}},
                {"not": {"not": cond(ids, B[2])}},
                {"any": [cond(ids, B[3]), blocked(ids, (E, "==", "no"))]},
            ]
        }
    )

    def outcomes(answers: dict) -> list[Outcome]:
        return [x.outcome for x in run(rule_file, answers).leaves]

    met, not_met = Outcome.MET, Outcome.NOT_MET
    open_, other = Outcome.OPEN, Outcome.NOT_APPLICABLE
    good = {B[0]: True, B[1]: False, B[2]: True, B[3]: True, E: "existing_beneficiary"}
    assert outcomes(good) == [met, met, other, met, met, other]
    bad = {B[0]: False, B[1]: True, B[2]: False, B[3]: False, E: "new_applicant"}
    assert outcomes(bad) == [not_met, not_met, open_, not_met, not_met, other]
    assert outcomes({}) == [open_] * 6


def test_assessment_carries_notices_and_closing_but_no_answers() -> None:
    rule_file = rules(cond(Ids(), N, ">=", 10000), not_covered=["something else"])
    result = assess(rule_file, {N: 77777}, reviewed=everything(rule_file), notices=["stale"])
    assert result.notices == ("stale",) and result.not_covered == ("something else",)
    assert result.closing == CLOSING and "official portal" in CLOSING
    assert "77777" not in repr(result)


def test_several_paths_share_the_common_rule() -> None:
    ids = Ids()
    rule_file = rules(
        cond(ids, B[0]),
        common=cond(ids, B[1]),
        paths=[
            {"id": "one", "label": "One", "rule": cond(ids, B[2])},
            {"id": "two", "label": "Two", "rule": cond(ids, B[3])},
        ],
    )

    def both(answers: dict) -> list[Verdict]:
        result = assess(rule_file, answers, reviewed=everything(rule_file))
        return [p.verdict for p in result.paths]

    assert both({B[1]: True, B[2]: True, B[3]: False}) == [YES, NO]
    assert both({B[1]: False, B[2]: True}) == [NO, NO]
    assert both({B[2]: True}) == [MAYBE, MAYBE]


# ---------------------------------------------------------------- answers


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("pm_kisan.nope", True),
        ("pmay_g.kcc_limit_inr", 5),  # another scheme
        (B[0], "yes"),
        (B[0], 1),
        (N, True),
        (N, "10000"),
        (N, -1),
        (N, float("nan")),
        (N, float("inf")),
        (E, "maybe"),
        (E, True),
    ],
)
def test_invalid_answers_are_refused(name: str, value: Any) -> None:
    rule_file = rules(cond(Ids(), B[0]))
    with pytest.raises(AnswerError) as exc:
        run(rule_file, {name: value})
    assert name in str(exc.value)


def test_answer_errors_never_contain_the_value() -> None:
    rule_file = rules(cond(Ids(), B[0]))
    for name, value in ((B[0], "secret-1"), (N, "secret-2"), (E, "secret-3"), (N, -424242)):
        with pytest.raises(AnswerError) as exc:
            run(rule_file, {name: value})
        assert "secret" not in str(exc.value) and "424242" not in str(exc.value)


def test_shared_attribute_is_accepted() -> None:
    rule_file = rules(cond(Ids(), B[0]))
    assert run(rule_file, {B[0]: True, "state": "Bihar"}).verdict is YES


def bounded_rules(op: str, value: Any) -> RuleFile:
    ids = Ids()
    leaf = cond(ids, "pmay_g.irrigated_acres_one_member", op, value)
    return rules(
        leaf,
        scheme_id="pmay_g",
        coverage="full",
    )


@pytest.mark.parametrize(
    ("op", "total", "expected"),
    [
        (">=", 2.4, NO),
        (">=", 2.5, MAYBE),
        (">", 2.5, NO),
        (">", 2.6, MAYBE),
        ("<=", 2.5, YES),
        ("<=", 2.6, MAYBE),
        ("<", 2.4, YES),
        ("<", 2.5, MAYBE),
        ("==", 1, MAYBE),
    ],
)
def test_an_upper_bound_can_settle_an_unanswered_number(op: str, total: float, expected) -> None:
    result = run(bounded_rules(op, 2.5), {"pmay_g.irrigated_acres_total": total})
    assert result.verdict is expected


def test_a_part_cannot_exceed_its_total() -> None:
    answers = {"pmay_g.irrigated_acres_total": 2, "pmay_g.irrigated_acres_one_member": 3}
    with pytest.raises(AnswerError, match="cannot be more than"):
        run(bounded_rules(">=", 2.5), answers)


def test_a_part_may_equal_its_total() -> None:
    answers = {"pmay_g.irrigated_acres_total": 3, "pmay_g.irrigated_acres_one_member": 3}
    assert run(bounded_rules(">=", 2.5), answers).verdict is YES


# ---------------------------------------------------------------- follow-up questions


def test_asks_only_for_what_can_change_the_verdict() -> None:
    rule_file = nested()
    assert set(run(rule_file, {}).ask) == {B[0], B[2], B[3], B[4], B[5]}
    assert run(rule_file, {B[0]: False}).ask == ()  # decided
    after = run(rule_file, {B[0]: True, B[2]: False, B[3]: True, B[4]: False})
    assert after.ask == (B[5],)
    # B3 is FALSE, so B4 and B5 cannot matter; only B0 is left
    assert run(rule_file, {B[2]: False, B[3]: False}).ask == (B[0],)


def test_does_not_ask_again_for_what_the_person_cannot_say() -> None:
    result = run(nested(), {B[0]: None, B[2]: False, B[3]: False})
    assert result.verdict is MAYBE and result.ask == ()


def test_does_not_ask_what_a_blocked_leaf_already_hides() -> None:
    ids = Ids()
    # all[ blocked, any[ B0, blocked ] ] is UNKNOWN whatever B0 is
    rule_file = rules({"all": [blocked(ids), {"any": [cond(ids, B[0]), blocked(ids)]}]})
    assert run(rule_file, {}).ask == ()


def test_asks_even_if_every_answer_leads_to_the_same_verdict() -> None:
    ids = Ids()
    # any[ B0, not B0 ] is TRUE for both answers, but UNKNOWN until one is given
    rule_file = rules({"any": [cond(ids, B[0]), {"not": cond(ids, B[0])}]})
    result = run(rule_file, {})
    assert result.verdict is MAYBE and result.ask == (B[0],)
    assert verdict(rule_file, {B[0]: True}) is verdict(rule_file, {B[0]: False}) is YES


def test_does_not_ask_what_could_only_matter_if_the_person_could_say_more() -> None:
    ids = Ids()
    # B1 could only matter if B0 were known to be FALSE, and the person cannot say
    rule_file = rules({"all": [blocked(ids), {"any": [cond(ids, B[0]), cond(ids, B[1])]}]})
    assert run(rule_file, {}).ask == (B[0], B[1])
    assert run(rule_file, {B[0]: None}).ask == ()


def test_asks_for_a_number_that_matters_only_between_two_close_limits() -> None:
    ids = Ids()
    gap = {"any": [cond(ids, N, "<=", 2.5), cond(ids, N, ">=", 3)]}
    rule_file = rules({"all": [blocked(ids), gap]})
    assert run(rule_file, {}).ask == (N,)
    assert verdict(rule_file, {N: 2.75}) is NO


def test_does_not_ask_for_a_part_when_its_total_is_too_small_to_matter() -> None:
    ids = Ids()
    part, total = "pmay_g.irrigated_acres_one_member", "pmay_g.irrigated_acres_total"
    enterprise = "pmay_g.registered_enterprise"
    rule = {"not": {"any": [cond(ids, part, ">=", 2.5), cond(ids, enterprise)]}}
    rule_file = rules(rule, scheme_id="pmay_g")
    assert run(rule_file, {}).ask == (part, enterprise)
    assert run(rule_file, {total: 2}).ask == (enterprise,)
    assert run(rule_file, {total: 2.5}).ask == (part, enterprise)


def test_asks_in_rule_order() -> None:
    ids = Ids()
    rule_file = rules({"all": [cond(ids, B[3]), cond(ids, B[1]), cond(ids, B[2])]})
    assert run(rule_file, {}).ask == (B[3], B[1], B[2])


def test_asks_for_a_total_before_its_part() -> None:
    ids = Ids()
    part, total = "pmay_g.irrigated_acres_one_member", "pmay_g.irrigated_acres_total"
    enterprise = "pmay_g.registered_enterprise"
    leaves = [cond(ids, enterprise), cond(ids, part, ">=", 2.5), cond(ids, total, ">=", 9)]
    rule_file = rules({"not": {"any": leaves}}, scheme_id="pmay_g")
    assert run(rule_file, {}).ask == (enterprise, total, part)
    # a total that cannot matter itself is not asked for just because of its part
    alone = rules({"not": cond(ids, part, ">=", 2.5)}, scheme_id="pmay_g")
    assert run(alone, {}).ask == (part,)


def test_exclusions_only_keeps_asking_until_every_exclusion_is_settled() -> None:
    ids = Ids()
    exclusions = {"any": [cond(ids, B[0]), blocked(ids, (E, "!=", "no"))]}
    rule_file = rules({"all": [{"not": exclusions}, blocked(ids)]}, coverage="exclusions_only")
    first = run(rule_file, {})
    assert first.verdict is MAYBE and first.ask == (B[0], E)
    # E cannot change the verdict any more, but it can settle "no exclusion applies"
    second = run(rule_file, {B[0]: False})
    assert second.ask == (E,) and second.no_exclusion_applies is False
    clear = run(rule_file, {B[0]: False, E: "no"})
    assert clear.verdict is MAYBE and clear.no_exclusion_applies is True and clear.ask == ()
    unsettled = run(rule_file, {B[0]: False, E: "new_applicant"})
    assert unsettled.verdict is MAYBE and unsettled.no_exclusion_applies is False
    assert run(rule_file, {B[0]: True}).verdict is NO


def test_no_exclusion_applies_is_never_set_for_full_coverage() -> None:
    assert run(rules(cond(Ids(), B[0])), {B[0]: True}).no_exclusion_applies is False


# ---------------------------------------------------------------- properties


def random_rule(rng: random.Random, ids: Ids, depth: int, fields: list[str]) -> dict:
    if depth == 1 or rng.random() < 0.25:
        if rng.random() < 0.2:
            if rng.random() < 0.4:
                return blocked(ids)
            field = rng.choice(fields)
            return blocked(ids, (field, *random_test(rng, field)))
        field = rng.choice(fields)
        return cond(ids, field, *random_test(rng, field))
    kind = rng.choice(["all", "any", "not"])
    if kind == "not":
        return {"not": random_rule(rng, ids, depth - 1, fields)}
    size = rng.randint(1, 3)
    return {kind: [random_rule(rng, ids, depth - 1, fields) for _ in range(size)]}


def random_test(rng: random.Random, field: str) -> tuple[str, Any]:
    if field == N:
        return rng.choice([">=", ">", "<", "<=", "=="]), rng.choice([10000, 20000])
    if field == E:
        return rng.choice(["==", "!="]), rng.choice(DOMAIN[E])
    return "==", rng.choice([True, False])


FIELDS = [B[0], B[1], E, N]
SEEDS = range(300)


def completions(fields: list[str]):
    for values in itertools.product(*(DOMAIN[f] for f in fields)):
        yield dict(zip(fields, values, strict=True))


def random_case(seed: int) -> tuple[RuleFile, dict, list[str]]:
    rng = random.Random(seed)
    rule_file = rules(random_rule(rng, Ids(), 4, FIELDS))
    answers = {f: rng.choice(DOMAIN[f]) for f in FIELDS if rng.random() < 0.4}
    return rule_file, answers, [f for f in FIELDS if f not in answers]


def test_answering_more_never_reverses_a_definite_verdict() -> None:
    definite = 0
    for seed in SEEDS:
        rule_file, answers, missing = random_case(seed)
        before = verdict(rule_file, answers)
        if before is MAYBE:
            continue
        definite += 1
        for extra in completions(missing):
            assert verdict(rule_file, {**answers, **extra}) is before, seed
    assert definite > 50  # the random rules are not all undecided


def test_an_attribute_not_asked_for_cannot_change_the_verdict() -> None:
    left_out = 0
    for seed in SEEDS:
        rule_file, answers, missing = random_case(seed)
        asked = run(rule_file, answers).ask
        for field in (f for f in missing if f not in asked):
            left_out += 1
            for extra in completions([f for f in missing if f != field]):
                known = {**answers, **extra}
                got = {verdict(rule_file, {**known, field: v}) for v in DOMAIN[field]}
                assert got == {verdict(rule_file, known)}, (seed, field, extra)
    assert left_out > 50


def test_an_attribute_asked_for_can_change_the_verdict() -> None:
    """Exact when each attribute appears once (as here); otherwise it may over-ask."""
    asked = 0
    for seed in SEEDS:
        rng = random.Random(seed)
        fields = FIELDS[:]
        rng.shuffle(fields)
        ids = Ids()
        items = [cond(ids, f, *random_test(rng, f)) for f in fields]
        items.insert(rng.randint(0, 4), blocked(ids))
        while len(items) > 1:
            k = rng.randint(2, min(3, len(items)))
            node = {rng.choice(["all", "any"]): items[:k]}
            items = [*items[k:], {"not": node} if rng.random() < 0.3 else node]
        try:
            rule_file = rules(items[0])
        except ValueError:
            continue  # deeper than the format allows
        for field in run(rule_file, {}).ask:
            asked += 1
            others = [f for f in FIELDS if f != field]
            assert any(
                len({verdict(rule_file, {**extra, field: v}) for v in DOMAIN[field]}) > 1
                for extra in completions(others)
            ), (seed, field)
    assert asked > 200


def test_following_the_questions_always_reaches_a_final_verdict() -> None:
    """Answering everything asked leaves nothing that could still change the verdict."""
    for seed in SEEDS:
        rule_file, answers, _ = random_case(seed)
        rng = random.Random(seed)
        answers = dict(answers)
        for _ in range(len(FIELDS) + 1):
            result = run(rule_file, answers)
            if not result.ask:
                break
            answers[result.ask[0]] = rng.choice(DOMAIN[result.ask[0]])
        assert result.ask == ()
        for extra in completions([f for f in FIELDS if f not in answers]):
            assert verdict(rule_file, {**answers, **extra}) is result.verdict, seed
