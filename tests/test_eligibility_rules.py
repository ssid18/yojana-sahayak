"""The rule files: what each row does, the limits on both sides, and the general rule that
unclear sources give "unknown". Expected results are written from the review tables."""

import random
from typing import Any

import pytest

from app.eligibility.attributes import NORTH_EAST_STATES, REGISTRY
from app.eligibility.engine import PathResult, Tri, Verdict, Why, assess
from app.eligibility.loader import DATA_DIR, load_rules
from app.eligibility.review_table import interpreted, render, table_path
from app.eligibility.schema import Blocked, Condition, comparison, leaves

YES, NO, MAYBE = Verdict.LIKELY_ELIGIBLE, Verdict.LIKELY_NOT_ELIGIBLE, Verdict.UNKNOWN
BOOKS = {s: load_rules(s) for s in ("pm_kisan", "pmay_u", "pmay_g")}
RULES = {s: book.rules for s, book in BOOKS.items()}
ALL = {s: frozenset(x.id for x in r.all_leaves()) for s, r in RULES.items()}

# Answers of a family every rule is satisfied for.
KISAN: dict[str, Any] = {
    "pm_kisan.owns_cultivable_land": True,
    "pm_kisan.name_in_land_records": True,
    "pm_kisan.land_state": "Bihar",
    "pm_kisan.land_acquired": "recorded_by_2019_02_01",
    "pm_kisan.institutional_land": False,
    "pm_kisan.constitutional_post": False,
    "pm_kisan.political_office": False,
    "pm_kisan.serving_govt_employee": "none",
    "pm_kisan.retired_govt_employee": "none",
    "pm_kisan.govt_pension_inr": 0,
    "pm_kisan.other_pension_inr": 0,
    "pm_kisan.income_tax_last_ay": False,
    "pm_kisan.practising_professional": "none",
    "pm_kisan.nri": "no",
}
COMMON_U: dict[str, Any] = {
    "pmay_u.annual_household_income_inr": 250000,
    "pmay_u.lives_in_covered_urban_area": True,
    "pmay_u.house_owned": "none",
    "pmay_u.housing_benefit_20y": "none",
    "pmay_u.earlier_house_curtailed": False,
    "pmay_u.other_vertical": "none",
}
URBAN: dict[str, Any] = {
    **COMMON_U,
    "pmay_u.blc_land": "own_land",
    "pmay_u.blc_work": "new_house",
    "pmay_u.iss_loan_timing": "on_or_after_2024_09_01",
    "pmay_u.iss_purpose": "purchase",
    "pmay_u.iss_loan_amount_inr": 2000000,
    "pmay_u.iss_house_value_inr": 3000000,
    "pmay_u.iss_carpet_area_sqm": 60,
    "pmay_u.iss_tenure_years": 15,
    "pmay_u.iss_property_already_subsidised": False,
    "pmay_u.iss_balance_transfer": False,
}
GRAMIN: dict[str, Any] = {
    "state": "Bihar",
    "pmay_g.pucca_wall_or_roof": "no",
    "pmay_g.rooms_all": 1,
    "pmay_g.rooms_main": 1,
    "pmay_g.motor_vehicle": "none",
    "pmay_g.farm_vehicle": "none",
    "pmay_g.kcc_limit_inr": 0,
    "pmay_g.government_employee": "none",
    "pmay_g.registered_enterprise": False,
    "pmay_g.highest_member_monthly_income_inr": 8000,
    "pmay_g.income_tax": "nobody",
    "pmay_g.professional_tax": "nobody",
    "pmay_g.irrigated_acres_total": 0,
    "pmay_g.irrigated_acres_one_member": 0,
    "pmay_g.unirrigated_acres_total": 0,
    "pmay_g.unirrigated_acres_one_member": 0,
}
BASE = {"pm_kisan": KISAN, "pmay_u": URBAN, "pmay_g": GRAMIN}


def paths(scheme: str, reviewed: frozenset[str] | None = None, **changes: Any):
    """Results by path, for the satisfied family with some answers changed."""
    answers = {**BASE[scheme], **{f"{scheme}.{k}": v for k, v in changes.items() if k != "state"}}
    if "state" in changes:
        answers["state"] = changes["state"]
    return evaluate(scheme, answers, reviewed)


def evaluate(
    scheme: str, answers: dict[str, Any], reviewed: frozenset[str] | None = None
) -> dict[str, PathResult]:
    ids = ALL[scheme] if reviewed is None else reviewed
    return {p.path_id: p for p in assess(RULES[scheme], answers, reviewed=ids).paths}


def kisan(**changes: Any) -> PathResult:
    return paths("pm_kisan", **changes)["main"]


def gramin(**changes: Any) -> PathResult:
    return paths("pmay_g", **changes)["main"]


# ---------------------------------------------------------------- one row at a time

# (row, changed answers, verdict). Every row of every table appears at least once.
KISAN_ROWS = [
    ("K1", {"owns_cultivable_land": False}, NO),
    ("K2", {"name_in_land_records": False}, NO),
    ("K3", {"owns_cultivable_land": False, "land_state": "Manipur"}, MAYBE),
    ("K3", {"name_in_land_records": False, "land_state": "Jharkhand"}, MAYBE),
    ("K4", {"land_acquired": "recorded_by_2019_02_01"}, YES),
    ("K5", {"land_acquired": "inherited_recorded_later"}, YES),
    ("K6", {"land_acquired": "other_recorded_later"}, MAYBE),
    ("K7", {"institutional_land": True}, NO),
    ("K8", {"constitutional_post": True}, NO),
    ("K9", {"political_office": True}, NO),
    ("K10", {"serving_govt_employee": "other"}, NO),
    ("K11", {"serving_govt_employee": "contract_or_temporary"}, MAYBE),
    ("K12", {"govt_pension_inr": 10000}, NO),
    ("K20", {"other_pension_inr": 10000}, MAYBE),
    ("K13", {"retired_govt_employee": "other"}, MAYBE),
    ("K14", {"income_tax_last_ay": True}, NO),
    ("K15", {"practising_professional": "listed"}, NO),
    ("K16", {"practising_professional": "other_profession"}, MAYBE),
    ("K17", {"nri": "new_applicant"}, NO),
    ("K18", {"nri": "existing_beneficiary"}, MAYBE),
    ("K19", {"nri": "some_members"}, MAYBE),
]
URBAN_ROWS = [
    ("U1", {"annual_household_income_inr": 900001}, {"blc": NO, "ahp": NO, "iss": NO}),
    ("U2", {"lives_in_covered_urban_area": False}, {"blc": NO, "ahp": NO, "iss": NO}),
    ("U3", {"house_owned": "pucca"}, {"blc": NO, "ahp": NO, "iss": NO}),
    ("U4", {"house_owned": "semi_pucca"}, {"blc": MAYBE, "ahp": MAYBE, "iss": MAYBE}),
    ("U5", {"housing_benefit_20y": "house_allotted"}, {"blc": NO, "ahp": NO, "iss": NO}),
    ("U6", {"housing_benefit_20y": "other_benefit"}, {"blc": MAYBE, "ahp": MAYBE, "iss": MAYBE}),
    ("U7", {"earlier_house_curtailed": True}, {"blc": NO, "ahp": NO, "iss": NO}),
    ("U8", {"other_vertical": "received"}, {"blc": NO, "ahp": NO, "iss": NO}),
    ("U9", {"other_vertical": "applied"}, {"blc": MAYBE, "ahp": MAYBE, "iss": MAYBE}),
    ("B1", {"annual_household_income_inr": 300000}, {"blc": YES, "ahp": YES, "iss": YES}),
    ("B2", {"annual_household_income_inr": 300001}, {"blc": MAYBE, "ahp": MAYBE, "iss": YES}),
    ("B3", {"blc_land": "own_land"}, {"blc": YES, "ahp": YES, "iss": YES}),
    ("B3", {"blc_land": "patta"}, {"blc": YES, "ahp": YES, "iss": YES}),
    ("B4", {"blc_land": "none"}, {"blc": MAYBE, "ahp": YES, "iss": YES}),
    ("B5", {"blc_work": "extension_or_renovation"}, {"blc": NO, "ahp": YES, "iss": YES}),
    ("A1", {"annual_household_income_inr": 300000}, {"blc": YES, "ahp": YES, "iss": YES}),
    ("A2", {"annual_household_income_inr": 900000}, {"blc": MAYBE, "ahp": MAYBE, "iss": YES}),
    ("S1", {"iss_loan_timing": "before_2024_09_01"}, {"blc": YES, "ahp": YES, "iss": NO}),
    ("S2", {"iss_purpose": "construction"}, {"blc": YES, "ahp": YES, "iss": YES}),
    ("S2", {"iss_purpose": "repurchase"}, {"blc": YES, "ahp": YES, "iss": YES}),
    ("S3", {"iss_purpose": "other"}, {"blc": YES, "ahp": YES, "iss": MAYBE}),
    ("S4", {"iss_loan_amount_inr": 2500001}, {"blc": YES, "ahp": YES, "iss": NO}),
    ("S5", {"iss_house_value_inr": 3500001}, {"blc": YES, "ahp": YES, "iss": NO}),
    ("S6", {"iss_carpet_area_sqm": 120.1}, {"blc": YES, "ahp": YES, "iss": NO}),
    ("S7", {"iss_tenure_years": 5.1}, {"blc": YES, "ahp": YES, "iss": YES}),
    ("S8", {"iss_tenure_years": 5}, {"blc": YES, "ahp": YES, "iss": MAYBE}),
    ("S9", {"iss_property_already_subsidised": True}, {"blc": YES, "ahp": YES, "iss": NO}),
    ("S10", {"iss_balance_transfer": True}, {"blc": YES, "ahp": YES, "iss": NO}),
]
GRAMIN_ROWS = [
    ("G1", {"pucca_wall_or_roof": "yes"}, NO),
    ("G23", {"pucca_wall_or_roof": "in_between"}, MAYBE),
    ("G2", {"rooms_main": 3, "rooms_all": 3}, NO),
    ("G3", {"rooms_main": 2, "rooms_all": 3}, MAYBE),
    ("G4", {"motor_vehicle": "owned"}, NO),
    ("G5", {"motor_vehicle": "kept_not_owned"}, MAYBE),
    ("G6", {"farm_vehicle": "owned"}, NO),
    ("G7", {"farm_vehicle": "kept_not_owned"}, MAYBE),
    ("G8", {"kcc_limit_inr": 50000}, NO),
    ("G9", {"government_employee": "regular"}, NO),
    ("G10", {"government_employee": "contract_or_other_body"}, MAYBE),
    ("G11", {"registered_enterprise": True}, NO),
    ("G12", {"highest_member_monthly_income_inr": 15001}, NO),
    ("G13", {"income_tax": "head"}, NO),
    ("G14", {"income_tax": "only_other_member"}, MAYBE),
    ("G15", {"professional_tax": "head"}, NO),
    ("G16", {"professional_tax": "only_other_member"}, MAYBE),
    ("G17", {"irrigated_acres_one_member": 2.5, "irrigated_acres_total": 2.5}, NO),
    ("G18", {"irrigated_acres_one_member": 2, "irrigated_acres_total": 2.5}, MAYBE),
    ("G19", {"unirrigated_acres_one_member": 5, "unirrigated_acres_total": 5}, NO),
    ("G20", {"unirrigated_acres_one_member": 4, "unirrigated_acres_total": 5}, MAYBE),
    ("G21", {"pucca_wall_or_roof": "yes", "state": "Delhi"}, MAYBE),
    ("G22", {}, MAYBE),
]


def check_row(result: PathResult, row: str, expected: Verdict) -> None:
    assert result.verdict is expected
    leaf = {x.id: x for x in result.leaves}[row]
    if expected is NO:
        assert row in result.deciding
    elif expected is MAYBE:
        assert leaf.value is Tri.UNKNOWN and leaf.why is Why.UNSETTLED
        assert result.ask == ()  # nothing left to ask: the sources are the limit


def test_the_satisfied_family_is_eligible_everywhere() -> None:
    assert kisan().verdict is YES
    assert {k: r.verdict for k, r in paths("pmay_u").items()} == dict.fromkeys(
        ("blc", "ahp", "iss"), YES
    )
    clear = gramin()
    assert clear.verdict is MAYBE and clear.no_exclusion_applies and clear.ask == ()


@pytest.mark.parametrize(("row", "changes", "expected"), KISAN_ROWS)
def test_pm_kisan_rows(row: str, changes: dict, expected: Verdict) -> None:
    check_row(kisan(**changes), row, expected)


@pytest.mark.parametrize(("row", "changes", "expected"), URBAN_ROWS)
def test_pmay_u_rows(row: str, changes: dict, expected: dict[str, Verdict]) -> None:
    results = paths("pmay_u", **changes)
    assert {k: r.verdict for k, r in results.items()} == expected
    for path_id, result in results.items():
        present = {x.id for x in result.leaves}
        if row in present and expected[path_id] is not YES:
            check_row(result, row, expected[path_id])


@pytest.mark.parametrize(("row", "changes", "expected"), GRAMIN_ROWS)
def test_pmay_g_rows(row: str, changes: dict, expected: Verdict) -> None:
    result = gramin(**changes)
    check_row(result, row, expected)
    assert result.no_exclusion_applies is (row == "G22")


@pytest.mark.parametrize(
    ("scheme", "rows"),
    [("pm_kisan", KISAN_ROWS), ("pmay_u", URBAN_ROWS), ("pmay_g", GRAMIN_ROWS)],
)
def test_every_row_is_tested(scheme: str, rows: list) -> None:
    assert {r[0] for r in rows} == ALL[scheme]


# ---------------------------------------------------------------- both sides of each limit


@pytest.mark.parametrize(
    ("kind", "pension", "expected"),
    [
        ("govt_pension_inr", 9999.99, YES),
        ("govt_pension_inr", 10000, NO),
        ("other_pension_inr", 9999.99, YES),
        ("other_pension_inr", 10000, MAYBE),
        ("other_pension_inr", 50000, MAYBE),
    ],
)
def test_pension_limits(kind: str, pension: float, expected: Verdict) -> None:
    assert kisan(**{kind: pension}).verdict is expected


def test_pensions_of_different_kinds_are_not_added_up() -> None:
    assert kisan(govt_pension_inr=6000, other_pension_inr=6000).verdict is YES


@pytest.mark.parametrize(
    ("income", "blc", "ahp", "iss"),
    [
        (0, YES, YES, YES),
        (300000, YES, YES, YES),
        (300000.01, MAYBE, MAYBE, YES),
        (600000, MAYBE, MAYBE, YES),
        (900000, MAYBE, MAYBE, YES),
        (900000.01, NO, NO, NO),
    ],
)
def test_income_limits(income: float, blc: Verdict, ahp: Verdict, iss: Verdict) -> None:
    results = paths("pmay_u", annual_household_income_inr=income)
    assert [results[p].verdict for p in ("blc", "ahp", "iss")] == [blc, ahp, iss]


@pytest.mark.parametrize(
    ("field", "inside", "outside", "beyond"),
    [
        ("iss_loan_amount_inr", 2500000, 2500000.01, NO),
        ("iss_house_value_inr", 3500000, 3500000.01, NO),
        ("iss_carpet_area_sqm", 120, 120.01, NO),
        ("iss_tenure_years", 5.01, 5, MAYBE),
    ],
)
def test_interest_subsidy_limits(field: str, inside, outside, beyond: Verdict) -> None:
    assert paths("pmay_u", **{field: inside})["iss"].verdict is YES
    assert paths("pmay_u", **{field: outside})["iss"].verdict is beyond


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"kcc_limit_inr": 49999}, MAYBE),
        ({"kcc_limit_inr": 50000}, NO),
        ({"highest_member_monthly_income_inr": 15000}, MAYBE),
        ({"highest_member_monthly_income_inr": 15000.01}, NO),
        ({"rooms_main": 2, "rooms_all": 2}, MAYBE),
        ({"rooms_main": 3, "rooms_all": 3}, NO),
        ({"irrigated_acres_one_member": 2.49, "irrigated_acres_total": 2.49}, MAYBE),
        ({"irrigated_acres_one_member": 2.5, "irrigated_acres_total": 9}, NO),
        ({"unirrigated_acres_one_member": 4.99, "unirrigated_acres_total": 4.99}, MAYBE),
        ({"unirrigated_acres_one_member": 5, "unirrigated_acres_total": 9}, NO),
    ],
)
def test_pmay_g_limits(changes: dict, expected: Verdict) -> None:
    result = gramin(**changes)
    assert result.verdict is expected
    assert result.no_exclusion_applies is (expected is MAYBE)


# ---------------------------------------------------------------- approved decisions


@pytest.mark.parametrize("state", sorted(REGISTRY["pm_kisan.land_state"].values))
def test_land_records_exception_is_for_the_north_east_and_jharkhand(state: str) -> None:
    open_state = state in NORTH_EAST_STATES or state == "Jharkhand"
    result = kisan(name_in_land_records=False, land_state=state)
    assert result.verdict is (MAYBE if open_state else NO)
    assert kisan(land_state=state).verdict is YES


def test_land_acquired_after_the_cut_off_is_never_not_eligible_by_itself() -> None:
    assert kisan(land_acquired="other_recorded_later").verdict is MAYBE
    assert kisan(land_acquired="other_recorded_later", income_tax_last_ay=True).verdict is NO
    assert BOOKS["pm_kisan"].notices and "2020" in BOOKS["pm_kisan"].notices[0]


@pytest.mark.parametrize(
    ("retired", "pension", "expected"),
    [
        ("other", 9999, MAYBE),
        ("other", 0, MAYBE),
        ("other", 10000, NO),
        ("other", 25000, NO),
        ("only_group_d", 0, YES),
        ("none", 0, YES),
    ],
)
def test_retired_employees(retired: str, pension: int, expected: Verdict) -> None:
    result = kisan(retired_govt_employee=retired, govt_pension_inr=pension)
    assert result.verdict is expected


@pytest.mark.parametrize(
    ("serving", "expected"),
    [("none", YES), ("only_group_d", YES), ("contract_or_temporary", MAYBE), ("other", NO)],
)
def test_serving_employees(serving: str, expected: Verdict) -> None:
    assert kisan(serving_govt_employee=serving).verdict is expected


@pytest.mark.parametrize(
    ("benefit", "expected"), [("none", YES), ("other_benefit", MAYBE), ("house_allotted", NO)]
)
def test_twenty_year_rule(benefit: str, expected: Verdict) -> None:
    results = paths("pmay_u", housing_benefit_20y=benefit)
    assert {r.verdict for r in results.values()} == {expected}


@pytest.mark.parametrize("house", ["none", "kutcha"])
def test_a_kutcha_house_is_no_obstacle(house: str) -> None:
    assert {r.verdict for r in paths("pmay_u", house_owned=house).values()} == {YES}


def test_no_loan_yet_is_no_obstacle() -> None:
    assert paths("pmay_u", iss_loan_timing="not_yet")["iss"].verdict is YES


@pytest.mark.parametrize("state", sorted(REGISTRY["state"].values))
def test_pmay_g_exclusions_do_not_reach_the_three_territories(state: str) -> None:
    outside = state in ("Delhi", "Chandigarh", "Puducherry")
    assert gramin(state=state, kcc_limit_inr=60000).verdict is (MAYBE if outside else NO)


def test_pmay_u_rental_housing_is_reported_as_not_covered() -> None:
    assert [p.id for p in RULES["pmay_u"].paths] == ["blc", "ahp", "iss"]
    assert any("ARH" in x for x in RULES["pmay_u"].not_covered)


# ---------------------------------------------------------------- the general rule


def random_answers(scheme: str, rng: random.Random) -> dict[str, Any]:
    """Any answers at all: a random subset of the attributes, with random values."""
    answers: dict[str, Any] = {}
    for path in RULES[scheme].paths:
        for leaf in leaves(RULES[scheme].tree(path)):
            test = comparison(leaf)
            if test is None or test.field in answers or rng.random() < 0.2:
                continue
            attribute = test.attribute
            if attribute.type == "number":
                limit = int(float(attribute.parse(test.value)))
                value: Any = rng.choice([0, limit, limit + 1])
            else:
                value = rng.choice(attribute.values or (True, False))
            answers[test.field] = None if rng.random() < 0.05 else value
    for name in list(answers):
        bound = REGISTRY[name].at_most
        if bound and answers.get(bound) is not None and answers[name] is not None:
            answers[name] = min(answers[name], answers[bound])
    return answers


@pytest.mark.parametrize("scheme", sorted(RULES))
def test_a_blocked_leaf_never_decides(scheme: str) -> None:
    """A "not eligible" verdict stands without every blocked leaf, so it never rests on a
    point the sources leave open; nor does an "eligible" verdict hide one that applies."""
    rng = random.Random(7)
    blocked = {x.id for x in RULES[scheme].all_leaves() if isinstance(x, Blocked)}
    seen = {NO: 0, YES: 0}
    for _ in range(1500):
        for result in evaluate(scheme, random_answers(scheme, rng)).values():
            if result.verdict is NO:
                seen[NO] += 1
                # The leaves that decide it include one taken from the text.
                assert set(result.deciding) - blocked
                for x in result.leaves:
                    if x.id in blocked and x.id in result.deciding:
                        assert x.value is Tri.FALSE  # it does not apply
            elif result.verdict is YES:
                seen[YES] += 1
    assert seen[NO] > 100
    assert RULES[scheme].coverage == "full" or seen[YES] == 0


def test_pmay_g_can_never_say_eligible() -> None:
    rng = random.Random(11)
    for _ in range(3000):
        for result in evaluate("pmay_g", random_answers("pmay_g", rng)).values():
            assert result.verdict is not YES


@pytest.mark.parametrize("scheme", sorted(RULES))
def test_nothing_is_decided_before_review(scheme: str) -> None:
    rng = random.Random(3)
    for _ in range(50):
        results = evaluate(scheme, random_answers(scheme, rng), frozenset())
        assert {r.verdict for r in results.values()} == {MAYBE}


@pytest.mark.parametrize("scheme", sorted(RULES))
def test_blocked_rows_that_do_not_apply_are_not_reported_as_open(scheme: str) -> None:
    always = {x.id for x in RULES[scheme].all_leaves() if isinstance(x, Blocked) and not x.when}
    for result in paths(scheme).values():
        assert {x.id for x in result.leaves if x.value is Tri.UNKNOWN} <= always
    assert always == ({"G22"} if scheme == "pmay_g" else set())


@pytest.mark.parametrize(
    ("changes", "row", "applies"),
    [
        ({"annual_household_income_inr": 300000}, "B2", False),
        ({"annual_household_income_inr": 300000.01}, "B2", True),
        ({"annual_household_income_inr": 300000}, "A2", False),
        ({"annual_household_income_inr": 300000.01}, "A2", True),
        ({"iss_tenure_years": 5}, "S8", True),
        ({"iss_tenure_years": 5.01}, "S8", False),
    ],
)
def test_blocked_rows_apply_exactly_from_their_limit(
    changes: dict, row: str, applies: bool
) -> None:
    found = [
        x.value
        for result in paths("pmay_u", **changes).values()
        for x in result.leaves
        if x.id == row
    ]
    assert found == [Tri.UNKNOWN if applies else Tri.FALSE]


# ---------------------------------------------------------------- missing answers

# Answers that do not matter for the satisfied family.
IRRELEVANT = {
    "pm_kisan": {"pm_kisan.land_state"},
    "pmay_u": set(),
    "pmay_g": {
        # Without exclusions the State does not matter; a part is bounded by its total.
        "state",
        "pmay_g.rooms_main",
        "pmay_g.irrigated_acres_one_member",
        "pmay_g.unirrigated_acres_one_member",
    },
}
MISSING = [(s, name) for s in BASE for name in BASE[s]]


@pytest.mark.parametrize(("scheme", "name"), MISSING)
def test_a_missing_answer_gives_unknown_and_is_asked_for(scheme: str, name: str) -> None:
    answers = {k: v for k, v in BASE[scheme].items() if k != name}
    for path_id, result in evaluate(scheme, answers).items():
        tree = RULES[scheme].tree(next(p for p in RULES[scheme].paths if p.id == path_id))
        used = {t.field for t in map(comparison, leaves(tree)) if t}
        if name in IRRELEVANT[scheme] or name not in used:
            assert result.ask == () and (result.verdict is YES or result.no_exclusion_applies)
        else:
            assert result.verdict is MAYBE and result.ask == (name,)
            assert not result.no_exclusion_applies


@pytest.mark.parametrize("scheme", sorted(RULES))
def test_with_no_answers_everything_relevant_is_asked(scheme: str) -> None:
    for path in RULES[scheme].paths:
        used = {t.field for t in map(comparison, leaves(RULES[scheme].tree(path))) if t}
        assert set(evaluate(scheme, {})[path.id].ask) == used


# ---------------------------------------------------------------- files and tables


@pytest.mark.parametrize("scheme", sorted(RULES))
def test_every_attribute_of_the_scheme_is_used(scheme: str) -> None:
    used = {t.field for t in map(comparison, RULES[scheme].all_leaves()) if t}
    own = {n for n, a in REGISTRY.items() if a.scheme == scheme}
    assert own <= used and used - own <= {"state"}
    assert set(BASE[scheme]) == used


@pytest.mark.parametrize("scheme", sorted(RULES))
def test_row_text_says_what_the_row_does(scheme: str) -> None:
    for leaf in RULES[scheme].all_leaves():
        text = (
            leaf.text.split(". ", 1)[1] if leaf.text[:4] in ("BLC.", "AHP.", "ISS.") else leaf.text
        )
        if isinstance(leaf, Blocked):
            assert text.startswith(("Unknown", 'Never "eligible"')), leaf.id
        else:
            assert isinstance(leaf, Condition)
            starts = ("Not eligible", "Needed:", "Accepted:", "Excluded if")
            assert text.startswith(starts), leaf.id


@pytest.mark.parametrize("scheme", sorted(RULES))
def test_review_table_is_up_to_date(scheme: str) -> None:
    assert table_path(scheme).read_text(encoding="utf-8") == render(RULES[scheme])


@pytest.mark.parametrize("scheme", sorted(RULES))
def test_review_table_lists_every_row_once_interpreted_first(scheme: str) -> None:
    rules = RULES[scheme]
    table = render(rules)
    ids = [line.split(" | ")[0].strip("| ") for line in table.splitlines() if line.startswith("| ")]
    rows = [i for i in ids if i in ALL[scheme]]
    assert sorted(rows) == sorted(ALL[scheme])
    unclear = [x.id for x in rules.all_leaves() if interpreted(x)]
    assert rows[: len(unclear)] == unclear
    assert all(c.id in ids for c in rules.caveats)


def test_rule_files_hold_no_review_status() -> None:
    for scheme in RULES:
        text = (DATA_DIR / "rules" / f"{scheme}.json").read_text(encoding="utf-8")
        assert "reviewed" not in text and "verified" not in text
