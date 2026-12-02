"""Replies the follow-up questions accept, shared by the CLI and the chat."""

from decimal import Decimal
from typing import Any

import pytest

from app.eligibility.attributes import REGISTRY
from app.eligibility.loader import load_rules
from app.eligibility.report import chat_prompt, next_question, parse_reply, read_reply

INCOME = "pmay_u.annual_household_income_inr"  # rupees per year
PENSION = "pm_kisan.other_pension_inr"  # rupees per month
ACRES = "pmay_g.irrigated_acres_total"
ROOMS = "pmay_g.rooms_all"
STATE = "state"
LAND_STATE = "pm_kisan.land_state"


@pytest.mark.parametrize(
    ("name", "reply", "expected"),
    [
        ("pm_kisan.income_tax_last_ay", "skip", None),
        ("pm_kisan.income_tax_last_ay", "Don't know", None),
        ("pm_kisan.income_tax_last_ay", "don’t know", None),
        ("pm_kisan.income_tax_last_ay", "not sure", None),
        (PENSION, "skip", None),
        (STATE, "skip", None),
        (INCOME, "3 lakh", 300000),
        (INCOME, "1.5 lakh", 150000),
        (INCOME, "1.1 lakhs", 110000),
        (INCOME, "₹2,50,000", 250000),
        (INCOME, "Rs.2500", 2500),
        (INCOME, "2 crore", 20000000),
        (INCOME, "250000 rupees per year", 250000),
        (PENSION, "Rs 9,999 per month", 9999),
        (ACRES, "2.5 acres", Decimal("2.5")),
        (ROOMS, "3 rooms", 3),
        (STATE, "Bihar", "Bihar"),
        (STATE, "  west   bengal ", "West Bengal"),
        (STATE, "Andaman & Nicobar Islands", "Andaman and Nicobar Islands"),
        (STATE, "jammu", "Jammu and Kashmir"),
        (STATE, "madhya", "Madhya Pradesh"),
        (STATE, "mah", "Maharashtra"),  # the start of only one name
        (LAND_STATE, "Assam", "Assam"),
        (LAND_STATE, "36", "West Bengal"),
    ],
)
def test_replies(name: str, reply: str, expected: Any) -> None:
    assert parse_reply(REGISTRY[name], reply) == expected


def test_lakh_is_exact() -> None:
    assert str(parse_reply(REGISTRY[INCOME], "1.1 lakh")) == "110000.0"


@pytest.mark.parametrize(
    ("name", "reply"),
    [
        (ACRES, "3 lakh"),  # lakh only for rupees
        (PENSION, "30000 per year"),  # a different unit than asked
        (PENSION, "2500 a month"),
        (INCOME, "about 3 lakh"),
        (INCOME, "3 lakh 50 thousand"),
        (INCOME, "1,2.3.4"),
        (ROOMS, "2.5 rooms"),
        (STATE, "UP"),  # no abbreviations
        (STATE, "ma"),  # too short to pick one
        (STATE, "Delhi NCR"),
        ("pm_kisan.nri", "No"),  # names only for States
        ("pm_kisan.nri", "Assam"),
        (STATE, "go"),  # 3 letters at least, even if only Goa starts so
        (STATE, "utt"),  # Uttar Pradesh or Uttarakhand
        (STATE, "and"),  # Andaman and Nicobar Islands or Andhra Pradesh
        ("pm_kisan.nri", "skipping"),
    ],
)
def test_replies_that_cannot_be_used(name: str, reply: str) -> None:
    with pytest.raises(ValueError, match="Please type"):
        parse_reply(REGISTRY[name], reply)


def test_a_part_cannot_exceed_its_total() -> None:
    rules = load_rules("pmay_g").rules
    with pytest.raises(ValueError, match="cannot be more than"):
        read_reply(rules, "pmay_g.rooms_main", {ROOMS: 2}, "3")
    assert read_reply(rules, "pmay_g.rooms_main", {ROOMS: 2}, "2") == 2


def test_chat_prompt() -> None:
    assert chat_prompt(REGISTRY["pm_kisan.income_tax_last_ay"]).endswith("\n[y / n]")
    assert chat_prompt(REGISTRY[PENSION]).endswith("\n[rupees per month]")
    assert chat_prompt(REGISTRY["pm_kisan.nri"]).endswith(
        "  4. Yes, and applying for the first time\n[number]"
    )
    assert chat_prompt(REGISTRY[STATE]).endswith("  36. West Bengal\n[number or name]")


def test_next_question() -> None:
    book = load_rules("pm_kisan")
    _, first = next_question(book, {})
    assert first == "pm_kisan.owns_cultivable_land"
    result, done = next_question(book, {"pm_kisan.income_tax_last_ay": True})
    assert done is None and result.paths[0].verdict.value == "likely not eligible"
