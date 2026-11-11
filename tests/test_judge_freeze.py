"""judge_v1 is frozen from pilot 20261111T090103Z_dev_judge (SCORING §9): its prompt and
schema hashes and the judge settings are pinned here, and, where that pilot's folder
exists locally, every input it sent rebuilds byte for byte from the current code. Any
edit to a judge prompt, schema or setting needs a new pilot."""

import json

import pytest

from app.config import get_settings
from eval import run_judge as rj
from eval.dataset import authorize_split
from eval.judge_input import (
    PROMPT_VERSION,
    behaviour_messages,
    build_view,
    citation_messages,
    load_prompt,
    messages_sha256,
)
from eval.judge_schema import schema_sha256
from eval.run_eval import REPORTS_DIR

FROZEN_FROM = "20261111T090103Z_dev_judge"
JUDGE_V1 = {
    "behaviour": {
        "max_completion_tokens": 4096,
        "prompt_sha256": "8029eae2bf3373f97178f74cbe68e947781126cd95ecc7cbe17e46f9d27cedbd",
        "schema_sha256": "58403bdd4f3c524afc765bcc542e1ba4a46d2cfb20addacb633565abd36b650a",
    },
    "citation": {
        "max_completion_tokens": 4096,
        "prompt_sha256": "0faf345d78eeba316287ec7d16e7ca8edb7f6f473a0466f49914550398a85e02",
        "schema_sha256": "41ce6660bd509b46d26e73ec9a4baf94239f9543ba93decaa55bd33a4626fc0c",
    },
}
JUDGE_V1_SETTINGS = {
    "groq_model": "openai/gpt-oss-20b",
    "llm_temperature": 0.0,
    "llm_reasoning_effort": "medium",
    "llm_max_completion_tokens": 4096,
    "llm_max_retries": 3,
}
PILOT = REPORTS_DIR / FROZEN_FROM


def test_the_prompts_schemas_and_settings_are_judge_v1(settings) -> None:  # noqa: ANN001
    assert PROMPT_VERSION == "judge_v1"
    current = {
        call: {
            "max_completion_tokens": rj.MAX_COMPLETION_TOKENS,
            "prompt_sha256": rj.prompt_sha256(call),
            "schema_sha256": schema_sha256(rj.SCHEMAS[call]),
        }
        for call in rj.CALL_TYPES
    }
    assert current == JUDGE_V1
    js = rj.judge_settings(settings)
    assert {k: getattr(js, k) for k in JUDGE_V1_SETTINGS} == JUDGE_V1_SETTINGS


@pytest.mark.skipif(
    not (PILOT / "inputs.jsonl").is_file(), reason="the frozen pilot's run folder is local only"
)
def test_the_frozen_pilots_23_inputs_rebuild_byte_for_byte() -> None:
    run = json.loads((PILOT / "run.json").read_text(encoding="utf-8"))
    assert run["fingerprint"]["call_types"] == JUDGE_V1
    answer = rj.load_answer_run(REPORTS_DIR, run["fingerprint"]["answer_run"]["run_id"])
    assert answer.files == run["fingerprint"]["answer_run"]["files"]
    records = rj.load_dataset(
        authorize_split("dev", None), answer.run["fingerprint"]["dataset_sha256"]
    )
    load = rj.load_chunks(get_settings(), answer.run)
    prompts = {call: load_prompt(call) for call in rj.CALL_TYPES}
    entries = [
        json.loads(x) for x in (PILOT / "inputs.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(entries) == 23
    for e in entries:
        row = answer.rows[e["id"]]
        view = build_view(records[e["id"]], row["answer"], rj.applicable_for(row))
        rebuilt = (
            behaviour_messages(view, prompts["behaviour"])
            if e["call"] == "behaviour"
            else citation_messages(view, e["sentence_index"], load, prompts["citation"])
        )
        stored = json.dumps(e["messages"], ensure_ascii=False).encode("utf-8")
        assert json.dumps(rebuilt, ensure_ascii=False).encode("utf-8") == stored, e["id"]
        assert messages_sha256(rebuilt) == e["sha256"]
