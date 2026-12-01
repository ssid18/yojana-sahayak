"""Whole people against the reviewed rules: the real files with the real review lock.

Each case is a made-up person, with the verdict worked out by hand from the review tables.
"""

import random
from typing import Any

import pytest

from app.eligibility.attributes import REGISTRY
from app.eligibility.engine import Assessment, PathResult, Verdict, Why, assess
from app.eligibility.loader import load_rules
from app.eligibility.schema import comparison, leaves

YES, NO, MAYBE = Verdict.LIKELY_ELIGIBLE, Verdict.LIKELY_NOT_ELIGIBLE, Verdict.UNKNOWN
BOOKS = {s: load_rules(s) for s in ("pm_kisan", "pmay_u", "pmay_g")}


def check(scheme: str, answers: dict[str, Any]) -> Assessment:
    book = BOOKS[scheme]
    full = {k if k == "state" else f"{scheme}.{k}": v for k, v in answers.items()}
    return assess(book.rules, full, reviewed=book.reviewed, notices=book.notices)


def path(assessment: Assessment, path_id: str = "main") -> PathResult:
    return next(p for p in assessment.paths if p.path_id == path_id)


# ---------------------------------------------------------------- the review lock


@pytest.mark.parametrize("scheme", sorted(BOOKS))
def test_every_rule_is_reviewed_in_its_current_form(scheme: str) -> None:
    """Fails if a rule, its sources, its attribute or the structure changes without review."""
    assert BOOKS[scheme].reviewed == {x.id for x in BOOKS[scheme].rules.all_leaves()}


# ---------------------------------------------------------------- PM-KISAN

FARMER: dict[str, Any] = {
    "owns_cultivable_land": True,
    "name_in_land_records": True,
    "land_state": "Bihar",
    "land_acquired": "recorded_by_2019_02_01",
    "institutional_land": False,
    "constitutional_post": False,
    "political_office": False,
    "serving_govt_employee": "none",
    "retired_govt_employee": "none",
    "govt_pension_inr": 0,
    "other_pension_inr": 0,
    "income_tax_last_ay": False,
    "practising_professional": "none",
    "nri": "no",
}
FARMERS = [
    ("small farmer with old land", {}, YES, ()),
    ("sharecropper without land", {"owns_cultivable_land": False}, NO, ("K1",)),
    ("owner not yet in the records", {"name_in_land_records": False}, NO, ("K2",)),
    (
        "tribal family on community land in Manipur",
        {
            "owns_cultivable_land": False,
            "name_in_land_records": False,
            "land_state": "Manipur",
        },
        MAYBE,
        ("K3",),
    ),
    (
        "Jharkhand family with land in an ancestor's name",
        {"name_in_land_records": False, "land_state": "Jharkhand"},
        MAYBE,
        ("K3",),
    ),
    (
        "Assam family with land in the records",
        {"land_state": "Assam"},
        YES,
        (),
    ),
    (
        "lives in Delhi, unrecorded land in Assam",
        {"name_in_land_records": False, "land_state": "Assam"},
        MAYBE,
        ("K3",),
    ),
    ("son who inherited in 2023", {"land_acquired": "inherited_recorded_later"}, YES, ()),
    ("bought by sale deed in 2021", {"land_acquired": "other_recorded_later"}, MAYBE, ("K6",)),
    (
        "bought in 2021 and pays income tax",
        {"land_acquired": "other_recorded_later", "income_tax_last_ay": True},
        NO,
        ("K14",),
    ),
    ("land of a trust", {"institutional_land": True}, NO, ("K7",)),
    ("wife is a former MLA", {"political_office": True}, NO, ("K9",)),
    ("husband is a serving clerk", {"serving_govt_employee": "other"}, NO, ("K10",)),
    ("husband is a serving peon (Group D)", {"serving_govt_employee": "only_group_d"}, YES, ()),
    (
        "wife is a contract health worker",
        {"serving_govt_employee": "contract_or_temporary"},
        MAYBE,
        ("K11",),
    ),
    (
        "retired teacher, pension 22,000",
        {"retired_govt_employee": "other", "govt_pension_inr": 22000},
        NO,
        ("K12",),
    ),
    (
        "retired clerk, pension 8,000",
        {"retired_govt_employee": "other", "govt_pension_inr": 8000},
        MAYBE,
        ("K13",),
    ),
    ("retired peon, pension 14,000", {"retired_govt_employee": "only_group_d"}, YES, ()),
    ("private pension of 12,000", {"other_pension_inr": 12000}, MAYBE, ("K20",)),
    ("private pension of 3,000", {"other_pension_inr": 3000}, YES, ()),
    ("widow with a family pension of 15,000", {"other_pension_inr": 15000}, MAYBE, ("K20",)),
    ("practising doctor", {"practising_professional": "listed"}, NO, ("K15",)),
    (
        "practising company secretary",
        {"practising_professional": "other_profession"},
        MAYBE,
        ("K16",),
    ),
    ("family abroad, first application", {"nri": "new_applicant"}, NO, ("K17",)),
    ("family abroad, already paid", {"nri": "existing_beneficiary"}, MAYBE, ("K18",)),
    ("husband works abroad, rest at home", {"nri": "some_members"}, MAYBE, ("K19",)),
    (
        "several open points at once",
        {"nri": "some_members", "other_pension_inr": 20000, "land_acquired": "other_recorded_later"},
        MAYBE,
        ("K6", "K20", "K19"),
    ),
    (
        "two exclusions at once",
        {"income_tax_last_ay": True, "serving_govt_employee": "other"},
        NO,
        ("K10", "K14"),
    ),
]  # fmt: skip


@pytest.mark.parametrize(
    ("changes", "expected", "rows"), [f[1:] for f in FARMERS], ids=[f[0] for f in FARMERS]
)
def test_pm_kisan_people(changes: dict, expected: Verdict, rows: tuple[str, ...]) -> None:
    result = path(check("pm_kisan", {**FARMER, **changes}))
    assert result.verdict is expected and result.ask == ()
    assert set(result.deciding if expected is NO else result.holding_open) >= set(rows)
    if expected is MAYBE:
        assert set(result.holding_open) == set(rows)


def test_pm_kisan_results_carry_the_staleness_notice() -> None:
    for changes in ({}, {"income_tax_last_ay": True}):
        notices = check("pm_kisan", {**FARMER, **changes}).notices
        assert len(notices) == 1 and "5-year eligibility window" in notices[0]


# ---------------------------------------------------------------- PMAY-U 2.0

TOWN: dict[str, Any] = {
    "annual_household_income_inr": 240000,
    "lives_in_covered_urban_area": True,
    "house_owned": "none",
    "housing_benefit_20y": "none",
    "earlier_house_curtailed": False,
    "other_vertical": "none",
    "blc_land": "none",
    "blc_work": "new_house",
    "iss_loan_timing": "not_yet",
    "iss_purpose": "purchase",
    "iss_loan_amount_inr": 1200000,
    "iss_house_value_inr": 2000000,
    "iss_carpet_area_sqm": 45,
    "iss_tenure_years": 15,
    "iss_property_already_subsidised": False,
    "iss_balance_transfer": False,
}
TOWNSPEOPLE = [
    ("poor family without land", {}, (MAYBE, YES, YES)),
    ("poor family with a plot", {"blc_land": "own_land"}, (YES, YES, YES)),
    ("slum family with a patta", {"blc_land": "patta"}, (YES, YES, YES)),
    (
        "wants to extend a kutcha house",
        {"blc_land": "own_land", "blc_work": "extension_or_renovation", "house_owned": "kutcha"},
        (NO, YES, YES),
    ),
    ("LIG family, 5 lakh", {"annual_household_income_inr": 500000}, (MAYBE, MAYBE, YES)),
    ("MIG family, 9 lakh", {"annual_household_income_inr": 900000}, (MAYBE, MAYBE, YES)),
    ("10 lakh a year", {"annual_household_income_inr": 1000000}, (NO, NO, NO)),
    ("village outside any planning area", {"lives_in_covered_urban_area": False}, (NO, NO, NO)),
    ("migrant with a pucca house in the village", {"house_owned": "pucca"}, (NO, NO, NO)),
    ("owns a tiled-roof house", {"house_owned": "semi_pucca"}, (MAYBE, MAYBE, MAYBE)),
    ("flat allotted 12 years ago", {"housing_benefit_20y": "house_allotted"}, (NO, NO, NO)),
    ("home loan subsidy in 2018", {"housing_benefit_20y": "other_benefit"}, (MAYBE, MAYBE, MAYBE)),
    ("earlier PMAY-U house curtailed", {"earlier_house_curtailed": True}, (NO, NO, NO)),
    ("already has ISS subsidy", {"other_vertical": "received"}, (NO, NO, NO)),
    ("applied for AHP, nothing yet", {"other_vertical": "applied"}, (MAYBE, MAYBE, MAYBE)),
    ("loan from 2023", {"iss_loan_timing": "before_2024_09_01"}, (MAYBE, YES, NO)),
    ("loan of 30 lakh", {"iss_loan_amount_inr": 3000000}, (MAYBE, YES, NO)),
    ("house worth 40 lakh", {"iss_house_value_inr": 4000000}, (MAYBE, YES, NO)),
    ("flat of 130 sqm", {"iss_carpet_area_sqm": 130}, (MAYBE, YES, NO)),
    ("4-year loan", {"iss_tenure_years": 4}, (MAYBE, YES, MAYBE)),
    ("loan for an extension", {"iss_purpose": "other"}, (MAYBE, YES, MAYBE)),
    ("resale flat subsidised before", {"iss_property_already_subsidised": True}, (MAYBE, YES, NO)),
    ("moved the loan to another bank", {"iss_balance_transfer": True}, (MAYBE, YES, NO)),
    (
        "open point and a definite bar together",
        {"house_owned": "semi_pucca", "annual_household_income_inr": 1500000},
        (NO, NO, NO),
    ),
]


@pytest.mark.parametrize(
    ("changes", "expected"), [t[1:] for t in TOWNSPEOPLE], ids=[t[0] for t in TOWNSPEOPLE]
)
def test_pmay_u_people(changes: dict, expected: tuple[Verdict, ...]) -> None:
    result = check("pmay_u", {**TOWN, **changes})
    assert tuple(p.verdict for p in result.paths) == expected
    assert all(p.ask == () for p in result.paths)
    for p in result.paths:
        # an "unknown" with every answer given always names a point the sources leave open
        assert (p.verdict is MAYBE) == bool(p.holding_open)
        whys = {x.why for x in p.leaves if x.id in p.holding_open}
        assert whys <= {Why.UNSETTLED}


def test_the_verticals_need_only_their_own_answers() -> None:
    common = {k: v for k, v in TOWN.items() if not k.startswith(("blc_", "iss_"))}
    result = check("pmay_u", common)
    assert path(result, "ahp").verdict is YES and path(result, "ahp").ask == ()
    assert {n.split(".")[1][:3] for n in path(result, "blc").ask} == {"blc"}
    assert {n.split(".")[1][:3] for n in path(result, "iss").ask} == {"iss"}


# ---------------------------------------------------------------- PMAY-G

VILLAGE: dict[str, Any] = {
    "state": "Odisha",
    "pucca_wall_or_roof": "no",
    "rooms_all": 2,
    "rooms_main": 1,
    "motor_vehicle": "none",
    "farm_vehicle": "none",
    "kcc_limit_inr": 30000,
    "government_employee": "none",
    "registered_enterprise": False,
    "highest_member_monthly_income_inr": 12000,
    "income_tax": "nobody",
    "professional_tax": "nobody",
    "irrigated_acres_total": 1,
    "irrigated_acres_one_member": 1,
    "unirrigated_acres_total": 2,
    "unirrigated_acres_one_member": 2,
}
VILLAGERS = [
    ("family in a kutcha room", {}, MAYBE, True),
    ("a member earns 12,000 a month", {"highest_member_monthly_income_inr": 12000}, MAYBE, True),
    ("a member earns 16,000 a month", {"highest_member_monthly_income_inr": 16000}, NO, False),
    ("pucca walls", {"pucca_wall_or_roof": "yes"}, NO, False),
    ("tiled roof", {"pucca_wall_or_roof": "in_between"}, MAYBE, False),
    ("three rooms", {"rooms_all": 3, "rooms_main": 3}, NO, False),
    ("two rooms and a kitchen", {"rooms_all": 3, "rooms_main": 2}, MAYBE, False),
    ("owns an auto-rickshaw", {"motor_vehicle": "owned"}, NO, False),
    ("drives a rented auto-rickshaw", {"motor_vehicle": "kept_not_owned"}, MAYBE, False),
    ("owns a tractor", {"farm_vehicle": "owned"}, NO, False),
    ("Kisan Credit Card of 1 lakh", {"kcc_limit_inr": 100000}, NO, False),
    ("a member is a peon in a ministry", {"government_employee": "regular"}, NO, False),
    (
        "a member works for a public company",
        {"government_employee": "contract_or_other_body"},
        MAYBE,
        False,
    ),
    ("registered shop", {"registered_enterprise": True}, NO, False),
    ("head pays income tax", {"income_tax": "head"}, NO, False),
    ("only a son pays income tax", {"income_tax": "only_other_member"}, MAYBE, False),
    ("head pays professional tax", {"professional_tax": "head"}, NO, False),
    (
        "one brother owns 3 irrigated acres",
        {"irrigated_acres_total": 3, "irrigated_acres_one_member": 3},
        NO,
        False,
    ),
    (
        "two brothers own 1.5 irrigated acres each",
        {"irrigated_acres_total": 3, "irrigated_acres_one_member": 1.5},
        MAYBE,
        False,
    ),
    (
        "6 unirrigated acres in one name",
        {"unirrigated_acres_total": 6, "unirrigated_acres_one_member": 6},
        NO,
        False,
    ),
    ("tractor owner in Puducherry", {"farm_vehicle": "owned", "state": "Puducherry"}, MAYBE, False),
]


@pytest.mark.parametrize(
    ("changes", "expected", "clear"), [v[1:] for v in VILLAGERS], ids=[v[0] for v in VILLAGERS]
)
def test_pmay_g_people(changes: dict, expected: Verdict, clear: bool) -> None:
    result = path(check("pmay_g", {**VILLAGE, **changes}))
    assert result.verdict is expected and result.ask == ()
    assert result.no_exclusion_applies is clear


# ---------------------------------------------------------------- asking in order


def random_person(scheme: str, rng: random.Random) -> dict[str, Any]:
    """A complete set of answers, mostly unremarkable so that verdicts vary."""
    base = {"pm_kisan": FARMER, "pmay_u": TOWN, "pmay_g": VILLAGE}[scheme]
    person = {k if k == "state" else f"{scheme}.{k}": v for k, v in base.items()}
    for name in rng.sample(sorted(person), k=rng.randint(0, 3)):
        a = REGISTRY[name]
        if a.type == "number":
            person[name] = rng.choice([0, 3, 6, 10000, 60000, 350000, 4000000])
        else:
            person[name] = rng.choice(a.values or (True, False))
    for name in person:
        bound = REGISTRY[name].at_most
        if bound:
            person[name] = min(person[name], person[bound])
    return person


@pytest.mark.parametrize("scheme", sorted(BOOKS))
def test_asking_step_by_step_gives_the_same_verdict_as_knowing_everything(scheme: str) -> None:
    rng = random.Random(scheme)
    book = BOOKS[scheme]
    saved = 0
    for _ in range(60):
        person = random_person(scheme, rng)
        full = assess(book.rules, person, reviewed=book.reviewed)
        known: dict[str, Any] = {}
        while True:
            result = assess(book.rules, known, reviewed=book.reviewed)
            ask = [n for p in result.paths for n in p.ask]
            if not ask:
                break
            known[ask[0]] = person[ask[0]]
        assert [p.verdict for p in result.paths] == [p.verdict for p in full.paths]
        assert [p.no_exclusion_applies for p in result.paths] == [
            p.no_exclusion_applies for p in full.paths
        ]
        saved += len(person) - len(known)
    assert saved > 0  # and it does not simply ask everything


@pytest.mark.parametrize("scheme", sorted(BOOKS))
def test_a_person_who_can_say_nothing_gets_unknown(scheme: str) -> None:
    book = BOOKS[scheme]
    for p in book.rules.paths:
        tests = [t for t in map(comparison, leaves(book.rules.tree(p))) if t]
        result = path(
            assess(book.rules, {t.field: None for t in tests}, reviewed=book.reviewed), p.id
        )
        assert result.verdict is MAYBE and result.ask == () and not result.no_exclusion_applies


# ---------------------------------------------------------------- questions of the dev set


def test_dev_set_questions_about_single_facts() -> None:
    # "If I buy farmland through a sale deed, am I eligible for PM-KISAN?"
    bought = {"land_acquired": "other_recorded_later"}
    assert path(check("pm_kisan", {**FARMER, **bought})).verdict is MAYBE
    # "Does the seller of farmland remain eligible after selling it?" (no land left)
    sold = path(check("pm_kisan", {**FARMER, "owns_cultivable_land": False}))
    assert sold.verdict is NO and "K1" in sold.deciding
    # "Under PMAY-G, a family member earning 12,000 a month makes the household ineligible?"
    earning = path(check("pmay_g", {**VILLAGE, "highest_member_monthly_income_inr": 12000}))
    assert earning.verdict is not NO
    # "Do government employees qualify for these schemes?"
    employee = path(check("pm_kisan", {"serving_govt_employee": "other"}))
    assert employee.verdict is NO and employee.deciding == ("K10",)
    member = path(check("pmay_g", {"state": "Bihar", "government_employee": "regular"}))
    assert member.verdict is NO and member.deciding == ("G9", "G21")  # G21: not a territory


@pytest.mark.parametrize(
    ("scheme", "must_ask"),
    [
        (
            "pm_kisan",  # "Am I eligible for PM-KISAN?"
            {
                "owns_cultivable_land",
                "land_acquired",
                "serving_govt_employee",
                "govt_pension_inr",
                "income_tax_last_ay",
                "practising_professional",
            },
        ),
        (
            "pmay_u",  # "Can I get a house under PMAY-U 2.0?"
            {
                "annual_household_income_inr",
                "lives_in_covered_urban_area",
                "house_owned",
                "housing_benefit_20y",
            },
        ),
        ("pmay_g", {"pucca_wall_or_roof", "kcc_limit_inr", "irrigated_acres_total"}),
    ],
)
def test_bare_eligibility_questions_get_follow_ups_not_a_verdict(
    scheme: str, must_ask: set[str]
) -> None:
    for p in check(scheme, {}).paths:
        assert p.verdict is MAYBE
        assert {f"{scheme}.{n}" for n in must_ask} <= set(p.ask)
