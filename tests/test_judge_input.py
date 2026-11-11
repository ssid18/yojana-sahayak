"""What the judge sees (eval/judge_input.py): the allow-list projection, notice filtering,
own-chunks-only citation calls, the answer model's passage format, and stability."""

import builtins
import json
import pathlib
import re
from pathlib import Path
from typing import get_args

import pytest

import eval.judge_input as ji
from app.rag.answer import user_message
from app.retrieval.dense import Retrieval, RetrievedChunk, Scope
from eval.dataset import Behaviour, EvalQuestion
from eval.judge_schema import OPTIONAL_FIELDS, applicable_fields
from tests.judge_fakes import CHUNKS, NOTICE_KISAN, RECORDS, SOURCES_SENTINEL, result_row
from tests.rag_fakes import payload

RECORD = {r["id"]: EvalQuestion.model_validate(r) for r in RECORDS}
CHUNK_RECORDS = {
    cid: {
        "chunk_id": cid,
        "scheme_id": scheme,
        "document_title": "Test document",
        "section": "Test section",
        "page_start": 3,
        "page_end": 3,
        "text": text,
    }
    for cid, (scheme, text) in CHUNKS.items()
}
EXCLUDED_KEYS = (
    "gold_chunk_ids",
    "gold_mode",
    "ranked",
    "score",
    "notes",
    "categories",
    "record_status",
    "is_factual",
    "abstain_reason",
    "abstain_source",
    "attempts",
    "metrics",
    "provisional",
    "pacing",
    "discarded_model_output",
    "context",
    "dropped",
    "warnings",
    "labels_added",
    "labels_rejected",
)


def view_of(rid: str) -> ji.JudgeView:
    row = result_row(RECORDS[[r["id"] for r in RECORDS].index(rid)])
    factual = sum(1 for s in row["answer"]["sentences"] if s["is_factual"])
    applicable = applicable_fields(
        row["expected_behaviour"], bool(row["answer"]["notices"]), factual
    )
    return ji.build_view(RECORD[rid], row["answer"], applicable)


def all_messages(rid: str, load=None) -> list[dict]:  # noqa: ANN001
    view = view_of(rid)
    load = load or ji.chunk_loader(CHUNK_RECORDS)
    messages = ji.behaviour_messages(view, "PROMPT")
    for s in ji.cited_sentences(view):
        messages += ji.citation_messages(view, s.index, load, "PROMPT")
    return messages


def test_the_view_holds_exactly_the_allow_list() -> None:
    assert ji.JUDGE_VIEW_FIELDS == (
        "question_id",
        "question",
        "expected_behaviour",
        "expected_schemes",
        "key_facts",
        "must_not_contain",
        "notices",
        "sentences",
        "applicable",
    )
    assert ji.VIEW_SENTENCE_FIELDS == (
        "index",
        "text",
        "scheme_id",
        "citation_numbers",
        "chunk_ids",
    )


@pytest.mark.parametrize("rid", ["d001", "d002", "d003", "d004", "d006", "d008"])
def test_no_excluded_field_reaches_any_message(rid: str) -> None:
    """Every excluded field of the fake row and record holds a SENTINEL string: gold ids,
    ranks and scores, notes, abstain reason, dropped sentences, warnings, provisional
    checks, discarded model output and the uncited context passage."""
    text = json.dumps(all_messages(rid), ensure_ascii=False)
    assert "SENTINEL" not in text
    assert "0.987654" not in text  # a retrieval score


def test_the_input_module_reads_no_excluded_key() -> None:
    """No excluded field is read: neither as a string key nor as an attribute."""
    source = Path(ji.__file__).read_text(encoding="utf-8")
    for key in EXCLUDED_KEYS:
        assert re.search(rf"[\"']{key}[\"']|\.{key}\b", source) is None, key


def test_notices_are_exactly_those_shown_in_order() -> None:
    answer = result_row(RECORDS[0])["answer"]
    answer["notices"] = [
        {"doc_id": "doc_kisan", "text": NOTICE_KISAN},
        {"doc_id": "doc_urban", "text": "Second notice shown."},
    ]
    view = ji.build_view(RECORD["d001"], answer, ())
    assert view.notices == (NOTICE_KISAN, "Second notice shown.")
    user = ji.behaviour_user_message(view)
    assert user.index(NOTICE_KISAN) < user.index("Second notice shown.")
    none_shown = view_of("d002")
    assert none_shown.notices == ()
    assert "Source notices shown before the answer (application text):\n(none)" in (
        ji.behaviour_user_message(none_shown)
    )


def listed(user: str, heading: str) -> list[str]:
    line = next(x for x in user.splitlines() if x.startswith(heading + ": "))
    value = line.removeprefix(heading + ": ")
    return [] if value == "(none)" else value.split(", ")


@pytest.mark.parametrize("behaviour", get_args(Behaviour))
@pytest.mark.parametrize("notices_shown", [False, True])
@pytest.mark.parametrize("factual", [0, 2])
def test_the_message_lists_exactly_the_fields_that_do_not_apply(
    behaviour: str, notices_shown: bool, factual: int
) -> None:
    applicable = applicable_fields(behaviour, notices_shown, factual)
    view = ji.build_view(RECORD["d001"], result_row(RECORDS[0])["answer"], applicable)
    user = ji.behaviour_user_message(view)
    applies = listed(user, "Optional fields that apply")
    null = listed(user, "Fields that do not apply (must be null)")
    assert applies == [f for f in OPTIONAL_FIELDS if f in applicable]
    assert null == [f for f in OPTIONAL_FIELDS if f not in applicable]
    assert sorted(applies + null) == sorted(OPTIONAL_FIELDS)


def test_the_builder_never_reads_sources_csv(monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[str] = []
    real_open, real_read = builtins.open, pathlib.Path.read_text

    def spy_open(file, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        opened.append(str(file))
        return real_open(file, *args, **kwargs)

    def spy_read(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        opened.append(str(self))
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(pathlib.Path, "read_text", spy_read)
    text = json.dumps(all_messages("d001"))
    assert not [p for p in opened if p.endswith("sources.csv")]
    assert SOURCES_SENTINEL not in text


def test_a_citation_call_holds_only_its_own_passages() -> None:
    asked: list[list[str]] = []
    base = ji.chunk_loader(CHUNK_RECORDS)

    def spy(ids):  # noqa: ANN001, ANN202
        asked.append(list(ids))
        return base(ids)

    view = view_of("d002")
    messages = ji.citation_messages(view, 0, spy, "PROMPT")
    assert asked == [["u01", "u02"]]
    found = re.findall(r"\[chunk_id: (\S+)\]", messages[1]["content"])
    assert found == ["u01", "u02"]
    for s in ji.cited_sentences(view_of("d001")):
        msg = ji.citation_messages(view_of("d001"), s.index, base, "PROMPT")[1]["content"]
        assert re.findall(r"\[chunk_id: (\S+)\]", msg) == list(s.chunk_ids)


def test_only_cited_sentences_get_a_citation_call() -> None:
    assert [s.index for s in ji.cited_sentences(view_of("d001"))] == [0, 1, 2]  # 1 non-factual
    assert [s.index for s in ji.cited_sentences(view_of("d003"))] == [1]
    assert ji.cited_sentences(view_of("d008")) == []


def test_an_unknown_chunk_is_an_error_not_a_skip() -> None:
    with pytest.raises(KeyError, match="not in the chunk files"):
        ji.chunk_loader(CHUNK_RECORDS)(["u01", "nope"])


def test_passages_use_the_answer_models_own_format() -> None:
    p = payload("u01", "pmay_u", text="Test Scheme Alpha gives each member a blue card.")
    retrieval = Retrieval(
        scope=Scope(mode="detected", schemes=["pmay_u"], per_scheme=False),
        chunks=[RetrievedChunk(payload=p, score=1.0)],
        queried=["pmay_u"],
        hits_per_scheme={},
        duration_ms=1.0,
    )
    block = ji.format_passage(p.model_dump())
    assert block in user_message("Q?", retrieval)


def test_messages_are_stable_and_keep_hindi_text_unchanged() -> None:
    hindi = "PM-KISAN: किसान को प्रति वर्ष ₹6,000 मिलते हैं।"
    answer = {
        "sentences": [
            {"text": hindi, "scheme_id": "pm_kisan", "citation_numbers": [1], "chunk_ids": ["k01"]}
        ],
        "notices": [],
    }
    view = ji.build_view(RECORD["d002"], answer, ())
    first = ji.behaviour_messages(view, "PROMPT")
    assert ji.messages_sha256(first) == ji.messages_sha256(ji.behaviour_messages(view, "PROMPT"))
    assert hindi in first[1]["content"]
    assert f"{hindi} [1]" in first[1]["content"]


def test_chunk_files_must_match_the_answer_runs_hashes() -> None:
    recorded = {"doc_a": {"version": 1, "chunks_sha256": "a" * 64}}
    ji.verify_chunk_files({"doc_a": {"version": 1, "chunks_sha256": "a" * 64, "x": 1}}, recorded)
    for current in (
        {"doc_a": {"version": 1, "chunks_sha256": "b" * 64}},
        {"doc_a": {"version": 2, "chunks_sha256": "a" * 64}},
        {},
        {**recorded, "doc_b": {"version": 1, "chunks_sha256": "c" * 64}},
    ):
        with pytest.raises(ji.ChunkHashMismatch):
            ji.verify_chunk_files(current, recorded)


def test_the_prompts_exist_and_are_versioned() -> None:
    assert ji.PROMPT_VERSION == "judge_v1"
    for call in ("behaviour", "citation"):
        text = ji.load_prompt(call)
        assert "Return JSON only" in text
    assert "contradicts none" in ji.load_prompt("citation")


SENTENCE_TYPE_TEXT = (
    "- sentence_type: what the answer sentence itself says. Decide from the sentence alone: "
    "not from the expected key facts, and not from any passage it cites.",
    '  - "scheme_fact": the sentence states scheme content as fact',
    'A sentence that also states scheme content is "scheme_fact", even if it also says the '
    "documents do not cover something.",
    'Example: "Scheme A: Each member gets a blue card, but the documents do not cover how to '
    'replace a lost card." → "scheme_fact".',
    '  - "not_covered": the sentence only describes what the documents or sources cover or do '
    "not cover, and states no scheme content.",
    "or states an expected key fact that is itself a coverage limitation",
    "Example: \"Scheme A: The available documents for this scheme do not cover the helpline's "
    'opening hours." → "not_covered".',
    '  - "referral_or_question": the sentence only points the user to the official portal or '
    "another authority, or asks the user for details, and states no scheme content.",
    'Example: "Scheme A: Please check the official portal for the current list." → '
    '"referral_or_question".',
)


def test_the_behaviour_message_defines_the_three_sentence_types_with_examples() -> None:
    system, user = ji.behaviour_messages(view_of("d001"), ji.load_prompt("behaviour"))
    text = system["content"]
    for part in SENTENCE_TYPE_TEXT:
        assert part in text, part
    assert "makes_factual_claim" not in text  # the judge returns the type; code derives it
    # the types sit under the sentences entry, before the optional fields
    assert text.index("sentences: one entry per answer sentence") < text.index("sentence_type:")
    assert text.index('"referral_or_question".') < text.index("Optional fields:")
    assert "opening hours" not in user["content"]  # examples are in the prompt only
