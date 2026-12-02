"""Attribute registry: every answer a rule may use, with its type, limits and meaning.

Attributes belong to one scheme, because the schemes define "family" differently
(PM-KISAN: husband, wife and minor children; PMAY-U 2.0: husband, wife and unmarried sons
and daughters; the PMAY-G document defines neither family nor household). Only the State of
residence is shared. The questions are drafts for the follow-up dialogue.
"""

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal

Value = bool | Decimal | str


@dataclass(frozen=True)
class Attribute:
    name: str
    type: Literal["bool", "number", "enum"]
    covers: str  # whose situation the answer describes
    question: str
    options: tuple[tuple[str, str], ...] = ()  # enum: (value, label)
    unit: str = ""
    whole: bool = False  # number: whole numbers only
    at_most: str | None = None  # number: cannot exceed this other attribute

    @property
    def scheme(self) -> str | None:
        """None for a shared attribute."""
        return self.name.split(".")[0] if "." in self.name else None

    @property
    def values(self) -> tuple[str, ...]:
        return tuple(value for value, _ in self.options)

    def parse(self, value: Any) -> Value:
        """The value in its canonical type. ValueError (without the value) if not allowed."""
        if self.type == "bool":
            if isinstance(value, bool):
                return value
            raise ValueError(f"{self.name}: expected true or false")
        if self.type == "enum":
            if isinstance(value, str) and value in self.values:
                return value
            raise ValueError(f"{self.name}: expected one of {', '.join(self.values)}")
        if isinstance(value, bool) or not isinstance(value, int | float | Decimal):
            raise ValueError(f"{self.name}: expected a number")
        number = Decimal(str(value))
        if not number.is_finite() or number < 0:
            raise ValueError(f"{self.name}: expected a number of 0 or more")
        if self.whole and number != number.to_integral_value():
            raise ValueError(f"{self.name}: expected a whole number")
        return number


NORTH_EAST_STATES = (
    "Arunachal Pradesh",
    "Assam",
    "Manipur",
    "Meghalaya",
    "Mizoram",
    "Nagaland",
    "Sikkim",
    "Tripura",
)
STATES = (
    "Andaman and Nicobar Islands",
    "Andhra Pradesh",
    "Arunachal Pradesh",
    "Assam",
    "Bihar",
    "Chandigarh",
    "Chhattisgarh",
    "Dadra and Nagar Haveli and Daman and Diu",
    "Delhi",
    "Goa",
    "Gujarat",
    "Haryana",
    "Himachal Pradesh",
    "Jammu and Kashmir",
    "Jharkhand",
    "Karnataka",
    "Kerala",
    "Ladakh",
    "Lakshadweep",
    "Madhya Pradesh",
    "Maharashtra",
    "Manipur",
    "Meghalaya",
    "Mizoram",
    "Nagaland",
    "Odisha",
    "Puducherry",
    "Punjab",
    "Rajasthan",
    "Sikkim",
    "Tamil Nadu",
    "Telangana",
    "Tripura",
    "Uttar Pradesh",
    "Uttarakhand",
    "West Bengal",
)
_STATE_OPTIONS = tuple((s, s) for s in STATES)

_YOU = "the applicant"
_K = "husband, wife and minor children"
_U = "husband, wife, unmarried sons and unmarried daughters"
_G = "the household (not defined in the PMAY-G document)"
# What "family" means in a scheme's questions; PMAY-G defines neither family nor household.
FAMILY_MEANS = {"pm_kisan": _K, "pmay_u": _U}
_GROUP_D = "Multi Tasking Staff / Class IV / Group D"
_TAX_OPTIONS = (
    ("nobody", "Nobody"),
    ("only_other_member", "Yes, but not the head of the household"),
    ("head", "Yes, the head of the household"),
)

_ATTRIBUTES = [
    Attribute(
        "state",
        "enum",
        _YOU,
        "Which State or Union Territory do you live in?",
        _STATE_OPTIONS,
    ),
    # --- PM-KISAN ---
    Attribute(
        "pm_kisan.owns_cultivable_land",
        "bool",
        _K,
        "Does your family own cultivable land?",
    ),
    Attribute(
        "pm_kisan.name_in_land_records",
        "bool",
        _K,
        "Is the name of someone in your family entered in the land records as owner?",
    ),
    Attribute(
        "pm_kisan.land_state",
        "enum",
        _K,
        "Which State or Union Territory is the land in?",
        _STATE_OPTIONS,
    ),
    Attribute(
        "pm_kisan.land_acquired",
        "enum",
        _K,
        "How did your family come to own the land? With several plots, choose the first "
        "option that fits any of them.",
        (
            ("recorded_by_2019_02_01", "In our name in the land records by 1 February 2019"),
            (
                "inherited_recorded_later",
                "Inherited on the owner's death, recorded after 1 February 2019",
            ),
            ("other_recorded_later", "Bought, gifted, partitioned or other, recorded later"),
        ),
    ),
    Attribute(
        "pm_kisan.institutional_land",
        "bool",
        _K,
        "Is the land held by an institution rather than by a person?",
    ),
    Attribute(
        "pm_kisan.constitutional_post",
        "bool",
        _K,
        "Does anyone in your family hold a constitutional post now, or did they before?",
    ),
    Attribute(
        "pm_kisan.political_office",
        "bool",
        _K,
        "Is or was anyone in your family a Minister or State Minister, a member of the Lok "
        "Sabha, Rajya Sabha, a State Legislative Assembly or Council, a Mayor of a Municipal "
        "Corporation, or a Chairperson of a District Panchayat?",
    ),
    Attribute(
        "pm_kisan.serving_govt_employee",
        "enum",
        _K,
        "Does anyone in your family work for a Central or State Government office, a PSE, an "
        "attached office or autonomous government institution, or (as a regular employee) a "
        "local body? If several options fit, choose the last one that does.",
        (
            ("none", "Nobody"),
            ("only_group_d", f"Only as {_GROUP_D}"),
            ("contract_or_temporary", "On contract or temporarily"),
            ("other", "As any other officer or employee"),
        ),
    ),
    Attribute(
        "pm_kisan.retired_govt_employee",
        "enum",
        _K,
        "Is anyone in your family retired from such an office? If several options fit, choose "
        "the last one that does.",
        (
            ("none", "Nobody"),
            ("only_group_d", f"Only from a {_GROUP_D} post"),
            ("other", "From any other post"),
        ),
    ),
    Attribute(
        "pm_kisan.govt_pension_inr",
        "number",
        _K,
        "What is the highest monthly pension anyone in your family receives as someone retired "
        "from a Central or State Government office, a PSE, an attached office or autonomous "
        f"government institution, or a local body, not counting people retired from a {_GROUP_D} "
        "post? Enter 0 if nobody does.",
        unit="rupees per month",
    ),
    Attribute(
        "pm_kisan.other_pension_inr",
        "number",
        _K,
        "What is the highest other monthly pension anyone in your family receives (from a "
        "private employer, a family pension, ...), not counting people retired from a "
        f"{_GROUP_D} post? Enter 0 if nobody does.",
        unit="rupees per month",
    ),
    Attribute(
        "pm_kisan.income_tax_last_ay",
        "bool",
        _K,
        "Did anyone in your family pay income tax in the last assessment year?",
    ),
    Attribute(
        "pm_kisan.practising_professional",
        "enum",
        _K,
        "Is anyone in your family registered with a professional body and practising that "
        "profession? If several options fit, choose the last one that does.",
        (
            ("none", "Nobody, or registered but not practising"),
            ("other_profession", "Yes, in a profession not listed below"),
            ("listed", "Yes: doctor, engineer, lawyer, chartered accountant or architect"),
        ),
    ),
    Attribute(
        "pm_kisan.nri",
        "enum",
        _K,
        "Is your family Non-resident Indian under the Income Tax Act, 1961?",
        (
            ("no", "No"),
            ("some_members", "Only some members are"),
            ("existing_beneficiary", "Yes, and already a PM-KISAN beneficiary"),
            ("new_applicant", "Yes, and applying for the first time"),
        ),
    ),
    # --- PMAY-U 2.0 ---
    Attribute(
        "pmay_u.annual_household_income_inr",
        "number",
        _U,
        "What is your household's annual income from all sources?",
        unit="rupees per year",
    ),
    Attribute(
        "pmay_u.lives_in_covered_urban_area",
        "bool",
        _U,
        "Do you live in a statutory town, or in a notified planning or development area?",
    ),
    Attribute(
        "pmay_u.house_owned",
        "enum",
        _U,
        "What is the best house anyone in your family owns, anywhere in India? (Survey form: "
        "pucca = concrete or stone slab roof; semi-pucca = asbestos, GI sheet or tiled roof; "
        "kutcha = grass/thatch, tarpaulin or wooden roof.)",
        (
            ("none", "No house"),
            ("kutcha", "A kutcha house"),
            ("semi_pucca", "A semi-pucca house"),
            ("pucca", "A pucca house"),
        ),
    ),
    Attribute(
        "pmay_u.housing_benefit_20y",
        "enum",
        _U,
        "In the last 20 years, what has anyone in your family received under a government "
        "housing scheme? If several options fit, choose the last one that does.",
        (
            ("none", "Nothing"),
            ("other_benefit", "Another housing benefit (money to build or buy, loan subsidy, ...)"),
            ("house_allotted", "A house was allotted"),
        ),
    ),
    Attribute(
        "pmay_u.earlier_house_curtailed",
        "bool",
        _U,
        "Was a house sanctioned to you under the earlier PMAY-U and then curtailed after "
        "31 December 2023?",
    ),
    Attribute(
        "pmay_u.other_vertical",
        "enum",
        _YOU,
        "Have you used another part (vertical) of PMAY-U 2.0?",
        (
            ("none", "No"),
            ("applied", "I have applied but received nothing"),
            ("received", "I have received a benefit"),
        ),
    ),
    Attribute(
        "pmay_u.blc_land",
        "enum",
        _U,
        "Do you have land to build the house on?",
        (
            ("own_land", "Yes, our own land"),
            ("patta", "Yes, land rights (patta) given by the State"),
            ("none", "No"),
        ),
    ),
    Attribute(
        "pmay_u.blc_work",
        "enum",
        _U,
        "What do you want to build?",
        (
            ("new_house", "A new house"),
            ("extension_or_renovation", "An enhancement, extension or renovation of a house"),
        ),
    ),
    Attribute(
        "pmay_u.iss_loan_timing",
        "enum",
        _YOU,
        "When was your home loan sanctioned and disbursed?",
        (
            ("not_yet", "I do not have one yet"),
            ("on_or_after_2024_09_01", "Both on or after 1 September 2024"),
            ("before_2024_09_01", "One or both before 1 September 2024"),
        ),
    ),
    Attribute(
        "pmay_u.iss_purpose",
        "enum",
        _YOU,
        "What is the home loan for?",
        (
            ("purchase", "Buying a house"),
            ("repurchase", "Buying a house that was owned before (re-purchase)"),
            ("construction", "Building a house"),
            ("other", "Something else"),
        ),
    ),
    Attribute(
        "pmay_u.iss_loan_amount_inr",
        "number",
        _YOU,
        "How much is the home loan?",
        unit="rupees",
    ),
    Attribute(
        "pmay_u.iss_house_value_inr",
        "number",
        _YOU,
        "What is the value of the house?",
        unit="rupees",
    ),
    Attribute(
        "pmay_u.iss_carpet_area_sqm",
        "number",
        _YOU,
        "What is the carpet area of the house?",
        unit="square metres",
    ),
    Attribute(
        "pmay_u.iss_tenure_years",
        "number",
        _YOU,
        "How long is the loan tenure?",
        unit="years",
    ),
    Attribute(
        "pmay_u.iss_property_already_subsidised",
        "bool",
        _YOU,
        "Has this property already received the interest subsidy under this scheme, for you "
        "or for an earlier owner?",
    ),
    Attribute(
        "pmay_u.iss_balance_transfer",
        "bool",
        _YOU,
        "Have you moved the loan from one lender to another (balance transfer)?",
    ),
    # --- PMAY-G ---
    Attribute(
        "pmay_g.pucca_wall_or_roof",
        "enum",
        _G,
        "Does the house you live in have a pucca wall or a pucca roof? If several options fit, "
        "choose the last one that does.",
        (
            ("no", "No"),
            ("in_between", "Something in between (such as tiles, asbestos or metal sheets)"),
            ("yes", "Yes"),
        ),
    ),
    Attribute(
        "pmay_g.rooms_all",
        "number",
        _G,
        "How many rooms does the house have, counting every room?",
        unit="rooms",
        whole=True,
    ),
    Attribute(
        "pmay_g.rooms_main",
        "number",
        _G,
        "How many rooms, not counting kitchen, bathroom, toilet, store and verandah?",
        unit="rooms",
        whole=True,
        at_most="pmay_g.rooms_all",
    ),
    Attribute(
        "pmay_g.motor_vehicle",
        "enum",
        _G,
        "Does your household have a motorised three- or four-wheeler?",
        (
            ("none", "No"),
            ("kept_not_owned", "We keep one but do not own it (rented, borrowed, employer's)"),
            ("owned", "We own one"),
        ),
    ),
    Attribute(
        "pmay_g.farm_vehicle",
        "enum",
        _G,
        "Does your household have mechanised three- or four-wheeler farm equipment?",
        (
            ("none", "No"),
            ("kept_not_owned", "We keep it but do not own it (rented, borrowed)"),
            ("owned", "We own it"),
        ),
    ),
    Attribute(
        "pmay_g.kcc_limit_inr",
        "number",
        _G,
        "What is the highest credit limit on any one Kisan Credit Card in your household? "
        "Enter 0 if there is none.",
        unit="rupees",
    ),
    Attribute(
        "pmay_g.government_employee",
        "enum",
        _G,
        "Does anyone in your household work for the government? If several options fit, choose "
        "the last one that does.",
        (
            ("none", "Nobody"),
            (
                "contract_or_other_body",
                "On contract, or for a public company, local or autonomous body",
            ),
            ("regular", "As a regular Central or State Government employee"),
        ),
    ),
    Attribute(
        "pmay_g.registered_enterprise",
        "bool",
        _G,
        "Does your household have a non-agricultural enterprise registered with the government?",
    ),
    Attribute(
        "pmay_g.highest_member_monthly_income_inr",
        "number",
        _G,
        "How much does the highest-earning member of your family earn per month?",
        unit="rupees per month",
    ),
    Attribute(
        "pmay_g.income_tax",
        "enum",
        _G,
        "Does anyone in your household pay income tax?",
        _TAX_OPTIONS,
    ),
    Attribute(
        "pmay_g.professional_tax",
        "enum",
        _G,
        "Does anyone in your household pay professional tax?",
        _TAX_OPTIONS,
    ),
    Attribute(
        "pmay_g.irrigated_acres_total",
        "number",
        _G,
        "How much irrigated land do all members of your household own together?",
        unit="acres",
    ),
    Attribute(
        "pmay_g.irrigated_acres_one_member",
        "number",
        _G,
        "How much irrigated land does the member with the most own alone?",
        unit="acres",
        at_most="pmay_g.irrigated_acres_total",
    ),
    Attribute(
        "pmay_g.unirrigated_acres_total",
        "number",
        _G,
        "How much unirrigated land do all members of your household own together?",
        unit="acres",
    ),
    Attribute(
        "pmay_g.unirrigated_acres_one_member",
        "number",
        _G,
        "How much unirrigated land does the member with the most own alone?",
        unit="acres",
        at_most="pmay_g.unirrigated_acres_total",
    ),
]
REGISTRY: dict[str, Attribute] = {a.name: a for a in _ATTRIBUTES}
