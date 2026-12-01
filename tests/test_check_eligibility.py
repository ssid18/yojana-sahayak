"""Eligibility CLI and the review lock command."""

import json
import re
import shutil
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from app.eligibility import review_lock
from app.eligibility.attributes import REGISTRY
from app.eligibility.loader import DATA_DIR, load_rules
from app.eligibility.review_table import main as table_main
from scripts import check_eligibility as cli


class Person:
    """Types one reply per question; records what was asked. Fails if asked one twice."""

    def __init__(self, replies: dict[str, str], default: str = "") -> None:
        self.replies, self.default, self.asked = replies, default, []

    def __call__(self, prompt: str) -> str:
        name = next(n for n, a in REGISTRY.items() if cli.prompt(a) == prompt)
        assert name not in self.asked, f"{name} was asked again"
        self.asked.append(name)
        reply = self.replies.get(name, self.default)
        if reply == "EOF":
            raise EOFError
        return reply


def run(capsys, *argv: str, read: Any = None) -> tuple[int, str, str]:
    code = cli.main(list(argv), read=read or (lambda _: "q"))
    out, err = capsys.readouterr()
    return code, out, err


def write(tmp_path: Path, answers: Any) -> str:
    file = tmp_path / "answers.json"
    file.write_text(json.dumps(answers), encoding="utf-8")
    return str(file)


# ---------------------------------------------------------------- answers from a file


def test_not_eligible_shows_the_deciding_rule_with_clause_and_page(capsys, tmp_path) -> None:
    file = write(tmp_path, {"pm_kisan.income_tax_last_ay": True})
    code, out, _ = run(capsys, "pm_kisan", "--answers", file)
    assert code == 0
    assert "PM-KISAN: LIKELY NOT ELIGIBLE" in out
    assert "K14" in out and "cl. 4.1(b)(v) (p.3)" in out
    assert "Cannot be settled" not in out and "could still change" not in out
    assert out.rstrip().endswith("Confirm on the official portal.")


def test_unsettled_point_is_explained_before_the_open_questions(capsys, tmp_path) -> None:
    file = write(tmp_path, {"pm_kisan.land_acquired": "other_recorded_later"})
    _, out, _ = run(capsys, "pm_kisan", "--answers", file)
    assert "PM-KISAN: UNKNOWN" in out and "Source notice: This document is dated 2020" in out
    assert "K6" in out and "That period has ended" in out
    assert "cl. 5.2 (p.3); cl. 5.3.3(ii) (p.4)" in out
    assert "K14" not in out  # only waiting for an answer: listed as a question instead
    assert REGISTRY["pm_kisan.income_tax_last_ay"].question in out


def test_cannot_say_is_reported(capsys, tmp_path) -> None:
    file = write(tmp_path, {"pm_kisan.income_tax_last_ay": None})
    _, out, _ = run(capsys, "pm_kisan", "--answers", file)
    assert "K14" in out and "Why unknown: the person cannot say." in out


ELIGIBLE = {
    "pm_kisan.owns_cultivable_land": True,
    "pm_kisan.name_in_land_records": True,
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


def test_eligible(capsys, tmp_path) -> None:
    _, out, _ = run(capsys, "pm_kisan", "--answers", write(tmp_path, ELIGIBLE))
    assert "PM-KISAN: LIKELY ELIGIBLE" in out
    assert "Because" not in out and "Cannot be settled" not in out


@pytest.mark.parametrize("scheme", cli.SCHEMES)
def test_all_shows_every_condition_with_clause_and_page(capsys, tmp_path, scheme: str) -> None:
    _, out, _ = run(capsys, scheme, "--answers", write(tmp_path, {}), "--all")
    rules = load_rules(scheme).rules
    lines = out[out.index("Every condition:") :].splitlines()
    for leaf in rules.all_leaves():
        line = next(x for x in lines if re.match(rf"    {leaf.id} ", x))
        assert leaf.text in line and re.search(r"\[\w.+ \(p\.\d+", line)
    assert all(c.text in out for c in rules.caveats)


def test_all_marks_outcomes(capsys, tmp_path) -> None:
    answers = {**ELIGIBLE, "pm_kisan.income_tax_last_ay": True, "pm_kisan.nri": "some_members"}
    _, out, _ = run(capsys, "pm_kisan", "--answers", write(tmp_path, answers), "--all")
    rows = {x.split()[0]: x for x in out.splitlines() if re.match(r"    K\d+ +(met|NOT|unk|-)", x)}
    assert re.match(r"    K1 +met ", rows["K1"]) and re.match(r"    K8 +met ", rows["K8"])
    assert re.match(r"    K14 +NOT MET ", rows["K14"])
    assert re.match(r"    K19 +unknown ", rows["K19"])
    assert re.match(r"    K18 +- ", rows["K18"])


def test_printed_page_numbers_are_shown(capsys, tmp_path) -> None:
    file = write(tmp_path, {"pmay_u.house_owned": "pucca"})
    _, out, _ = run(capsys, "pmay_u", "--answers", file, "--path", "ahp")
    assert "(AHP): LIKELY NOT ELIGIBLE" in out and "cl. 1.3 (p.15, printed 1)" in out
    assert "(BLC)" not in out and "(ISS)" not in out.split("Also note")[0]
    assert "Not checked: Affordable Rental Housing (ARH)" in out


VILLAGE = {
    "state": "Odisha",
    "pmay_g.pucca_wall_or_roof": "no",
    "pmay_g.rooms_all": 1,
    "pmay_g.motor_vehicle": "none",
    "pmay_g.farm_vehicle": "none",
    "pmay_g.kcc_limit_inr": 0,
    "pmay_g.government_employee": "none",
    "pmay_g.registered_enterprise": False,
    "pmay_g.highest_member_monthly_income_inr": 8000,
    "pmay_g.income_tax": "nobody",
    "pmay_g.professional_tax": "nobody",
    "pmay_g.irrigated_acres_total": 0,
    "pmay_g.unirrigated_acres_total": 0,
}


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, "UNKNOWN: no listed exclusion applies. This does not mean eligible."),
        ({"pmay_g.kcc_limit_inr": 50000}, "LIKELY EXCLUDED"),
        ({"pmay_g.income_tax": "only_other_member"}, "PMAY-G (exclusions only): UNKNOWN\n"),
    ],
)
def test_pmay_g_wording(capsys, tmp_path, changes: dict, expected: str) -> None:
    _, out, _ = run(capsys, "pmay_g", "--answers", write(tmp_path, {**VILLAGE, **changes}))
    assert expected in out
    assert "LIKELY ELIGIBLE" not in out


def test_json_output(capsys, tmp_path) -> None:
    file = write(tmp_path, {"pmay_u.annual_household_income_inr": 987654})
    code, out, _ = run(capsys, "pmay_u", "--answers", file, "--json")
    data = json.loads(out)
    assert code == 0 and [p["path_id"] for p in data["paths"]] == ["blc", "ahp", "iss"]
    blc = data["paths"][0]
    assert blc["verdict"] == "likely not eligible" and "U1" in blc["deciding"]
    u1 = next(c for c in blc["conditions"] if c["id"] == "U1")
    assert u1["outcome"] == "not met" and u1["sources"][0]["clause"] == "3.1"
    _, out, _ = run(capsys, "pmay_u", "--answers", file, "--json", "--path", "iss")
    assert [p["path_id"] for p in json.loads(out)["paths"]] == ["iss"]


@pytest.mark.parametrize("extra", [[], ["--all"], ["--json"]])
def test_answers_are_never_printed(capsys, tmp_path, extra: list[str]) -> None:
    file = write(tmp_path, {"pmay_u.annual_household_income_inr": 123457})
    _, out, err = run(capsys, "pmay_u", "--answers", file, *extra)
    assert "123457" not in out + err and "123,457" not in out + err


@pytest.mark.parametrize(
    ("answers", "message"),
    [
        ({"pm_kisan.nope": 77731}, "not an attribute"),
        ({"pmay_g.kcc_limit_inr": 77731}, "not an attribute"),
        ({"pm_kisan.nri": "77731"}, "expected one of"),
        ({"pm_kisan.govt_pension_inr": -77731}, "0 or more"),
        ([77731], "expected an object"),
    ],
)
def test_bad_answers_are_refused_without_repeating_them(
    capsys, tmp_path, answers: Any, message: str
) -> None:
    code, out, err = run(capsys, "pm_kisan", "--answers", write(tmp_path, answers))
    assert code == 1 and message in err and "77731" not in out + err


def test_unreadable_answers_file(capsys, tmp_path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    for file in (bad, tmp_path / "missing.json"):
        code, _, err = run(capsys, "pm_kisan", "--answers", str(file))
        assert code == 1 and "cannot read" in err


def test_unknown_scheme_or_path_is_refused(capsys) -> None:
    for argv in (["pm_jay"], ["pmay_u", "--path", "arh"], ["pm_kisan", "--path", "blc"]):
        with pytest.raises(SystemExit):
            cli.main(argv)
    capsys.readouterr()


@pytest.mark.parametrize("scheme", cli.SCHEMES)
def test_questions_lists_every_attribute_of_the_scheme(capsys, scheme: str) -> None:
    code, out, _ = run(capsys, scheme, "--questions")
    assert code == 0
    for name, a in REGISTRY.items():
        listed = any(line.startswith(f"{name}: ") for line in out.splitlines())
        assert listed == (a.scheme == scheme or (name == "state" and scheme == "pmay_g"))


# ---------------------------------------------------------------- dialogue


def test_dialogue_stops_as_soon_as_the_verdict_is_definite(capsys) -> None:
    person = Person({"pm_kisan.owns_cultivable_land": "n", "pm_kisan.land_state": "4"})
    _, out, _ = run(capsys, "pm_kisan", read=person)  # 4 = Assam
    assert person.asked[0] == "pm_kisan.owns_cultivable_land"
    elsewhere = Person({"pm_kisan.owns_cultivable_land": "n", "pm_kisan.land_state": "5"})
    _, out, _ = run(capsys, "pm_kisan", read=elsewhere)  # 5 = Bihar
    assert elsewhere.asked[-1] == "pm_kisan.land_state" and "LIKELY NOT ELIGIBLE" in out
    assert len(elsewhere.asked) < len(person.asked)


def test_dialogue_to_an_eligible_verdict(capsys) -> None:
    replies = {
        "pm_kisan.owns_cultivable_land": "YES",
        "pm_kisan.name_in_land_records": "y",
        "pm_kisan.land_acquired": "1",
        "pm_kisan.serving_govt_employee": "1",
        "pm_kisan.retired_govt_employee": "1",
        "pm_kisan.govt_pension_inr": "0",
        "pm_kisan.other_pension_inr": "Rs. 2,500",
        "pm_kisan.practising_professional": "1",
        "pm_kisan.nri": "1",
    }
    person = Person(replies, default="n")
    _, out, _ = run(capsys, "pm_kisan", read=person)
    assert "PM-KISAN: LIKELY ELIGIBLE" in out
    assert len(person.asked) == len(set(person.asked)) == 13  # the State is not needed
    assert "2500" not in out and "2,500" not in out


def test_dialogue_with_enter_for_everything_ends_unknown(capsys) -> None:
    person = Person({})
    _, out, _ = run(capsys, "pm_kisan", read=person)
    assert "PM-KISAN: UNKNOWN" in out and "the person cannot say" in out
    assert len(person.asked) == len(set(person.asked))  # nothing is asked twice


@pytest.mark.parametrize("reply", ["q", "QUIT", "EOF"])
def test_dialogue_can_be_stopped(capsys, reply: str) -> None:
    person = Person({}, default=reply)
    code, out, _ = run(capsys, "pmay_g", read=person)
    assert code == 0 and len(person.asked) == 1
    assert "Answers that could still change this" in out


def test_dialogue_for_one_path_asks_only_its_questions(capsys) -> None:
    person = Person({}, default="")
    run(capsys, "pmay_u", "--path", "blc", read=person)
    assert not any(n.startswith("pmay_u.iss_") for n in person.asked)
    everything = Person({}, default="")
    run(capsys, "pmay_u", read=everything)
    assert len(everything.asked) > len(person.asked)


def test_dialogue_asks_again_after_a_reply_it_cannot_use(capsys) -> None:
    name = "pm_kisan.owns_cultivable_land"
    replies = iter(["maybe", "1", "n"])
    asked = []

    def read(prompt: str) -> str:
        if prompt == cli.prompt(REGISTRY[name]):
            asked.append(prompt)
            return next(replies)
        return "q"

    _, out, _ = run(capsys, "pm_kisan", read=read)
    assert len(asked) == 3 and out.count("Please type y or n.") == 2 and "maybe" not in out


def test_dialogue_refuses_a_part_larger_than_its_total(capsys) -> None:
    total, part = "pmay_g.rooms_all", "pmay_g.rooms_main"
    asked = []

    def read(prompt: str) -> str:
        name = next(n for n, a in REGISTRY.items() if cli.prompt(a) == prompt)
        asked.append(name)
        assert len(asked) < 100, "asking without end"
        if name == total:
            return "4"
        if name == part:
            return "9" if asked.count(part) == 1 else "2"
        return "1" if part not in asked else "q"

    _, out, _ = run(capsys, "pmay_g", read=read)
    assert asked.index(total) < asked.index(part) and asked.count(part) == 2
    assert "cannot be more than" in out


@pytest.mark.parametrize(
    ("name", "reply", "expected"),
    [
        ("pm_kisan.income_tax_last_ay", " Y ", True),
        ("pm_kisan.income_tax_last_ay", "no", False),
        ("pm_kisan.income_tax_last_ay", "  ", None),
        ("pm_kisan.nri", "4", "new_applicant"),
        ("pm_kisan.nri", "", None),
        ("pmay_u.annual_household_income_inr", "2,50,000", 250000),
        ("pmay_u.annual_household_income_inr", "Rs 300000", 300000),
        ("pmay_g.irrigated_acres_total", "2.5", 2.5),
        ("pmay_g.rooms_all", "2", 2),
    ],
)
def test_parse_reply(name: str, reply: str, expected: Any) -> None:
    assert cli.parse_reply(REGISTRY[name], reply) == expected


@pytest.mark.parametrize(
    ("name", "reply"),
    [
        ("pm_kisan.income_tax_last_ay", "1"),
        ("pm_kisan.income_tax_last_ay", "true"),
        ("pm_kisan.nri", "0"),
        ("pm_kisan.nri", "5"),
        ("pm_kisan.nri", "no"),
        ("pmay_u.annual_household_income_inr", "two lakh"),
        ("pmay_u.annual_household_income_inr", "-5"),
        ("pmay_u.annual_household_income_inr", "nan"),
        ("pmay_u.annual_household_income_inr", "inf"),
        ("pmay_g.rooms_all", "2.5"),
    ],
)
def test_replies_that_cannot_be_used(name: str, reply: str) -> None:
    with pytest.raises(ValueError, match="Please type") as exc:
        cli.parse_reply(REGISTRY[name], reply)
    assert reply not in str(exc.value) or reply in "0123456789"


def test_the_cli_writes_nothing(capsys, tmp_path, monkeypatch) -> None:
    file = write(tmp_path, ELIGIBLE)
    before = sorted(p.name for p in tmp_path.iterdir())

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the CLI must not write files")

    for name in ("write_text", "write_bytes", "mkdir", "touch"):
        monkeypatch.setattr(Path, name, refuse)
    assert run(capsys, "pm_kisan", "--answers", file)[0] == 0
    assert run(capsys, "pmay_u", read=Person({}))[0] == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == before


# ---------------------------------------------------------------- review lock


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """A copy of the rule files, without any review."""
    shutil.copytree(DATA_DIR / "rules", tmp_path / "rules")
    (tmp_path / "rules" / "reviews.json").unlink()
    for name in ("manifest.csv", "sources.csv"):
        shutil.copy(DATA_DIR / name, tmp_path / name)
    return tmp_path


def lock(data: Path, scheme: str, *rejected: str) -> tuple[int, int]:
    return review_lock.lock(
        scheme, reviewed_on=date(2026, 1, 2), except_ids=frozenset(rejected), data_dir=data
    )


def test_lock_records_the_review(data: Path) -> None:
    assert load_rules("pm_kisan", data).reviewed == frozenset()
    approved, total = lock(data, "pm_kisan", "K12")
    assert approved == total - 1
    book = load_rules("pm_kisan", data)
    assert book.reviewed == {x.id for x in book.rules.all_leaves()} - {"K12"}
    assert load_rules("pmay_g", data).reviewed == frozenset()


def test_lock_keeps_the_other_schemes(data: Path) -> None:
    lock(data, "pm_kisan")
    lock(data, "pmay_g")
    assert load_rules("pm_kisan", data).reviewed and load_rules("pmay_g", data).reviewed
    raw = json.loads((data / "rules" / "reviews.json").read_text(encoding="utf-8"))
    assert list(raw) == ["pm_kisan", "pmay_g"]
    assert raw["pm_kisan"]["reviewed_on"] == "2026-01-02"


def test_lock_refuses_a_table_that_is_out_of_date(data: Path) -> None:
    rules = data / "rules" / "pm_kisan.json"
    text = rules.read_text(encoding="utf-8")
    rules.write_text(text.replace("owns cultivable land.", "owns land."), encoding="utf-8")
    with pytest.raises(review_lock.LockError, match="out of date"):
        lock(data, "pm_kisan")
    (data / "rules" / "review" / "pmay_u.md").unlink()
    with pytest.raises(review_lock.LockError, match="out of date"):
        lock(data, "pmay_u")
    assert not (data / "rules" / "reviews.json").exists()


def test_lock_refuses_unknown_rows_and_changed_documents(data: Path) -> None:
    with pytest.raises(review_lock.LockError, match="no such rows: K99"):
        lock(data, "pm_kisan", "K99")
    manifest = data / "manifest.csv"
    text = manifest.read_text(encoding="utf-8")
    manifest.write_text(re.sub(r",[0-9a-f]{64},", "," + "0" * 64 + ",", text), encoding="utf-8")
    with pytest.raises(ValueError, match="has changed"):
        lock(data, "pm_kisan")


def test_editing_a_locked_rule_makes_it_unknown_again(data: Path) -> None:
    lock(data, "pm_kisan")
    rules = data / "rules" / "pm_kisan.json"
    text = rules.read_text(encoding="utf-8")
    assert text.count('"value": 10000') == 2  # K12 and K20
    rules.write_text(text.replace('"value": 10000', '"value": 20000'), encoding="utf-8")
    book = load_rules("pm_kisan", data)
    assert {x.id for x in book.rules.all_leaves()} - book.reviewed == {"K12", "K20"}


def test_lock_command(capsys) -> None:
    assert review_lock.main(["pm_kisan", "--reviewed-on", "2026-01-02", "--except", "K99"]) == 1
    assert "no such rows" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        review_lock.main(["pm_kisan"])  # the date is required
    capsys.readouterr()


def test_table_check_passes_for_the_committed_tables(capsys) -> None:
    assert table_main(["--check"]) == 0
    assert capsys.readouterr().out.count("up to date") == 3
