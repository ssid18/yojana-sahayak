"""Pilot sanity report (eval/judge_sanity.py) on a fictional judge run: written into the
judge run's own folder, every gate computed, the label table complete, and failures
reported. No API, model, index or real eval file is touched."""

import json
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

import eval.judge_sanity as sanity
import eval.run_judge as rj
from app.llm.provider import GroqProvider
from eval.pacing import retry_allowed
from tests.judge_fakes import (
    ANSWER_RUN,
    GROQ_KEY,
    Clock,
    JudgeServer,
    build_env,
    default_behaviour,
    ok,
)


@pytest.fixture
def jenv(settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:  # noqa: ANN001
    keyed = settings.model_copy(update={"groq_api_key": SecretStr(GROQ_KEY)})
    env = build_env(keyed, tmp_path)
    monkeypatch.setattr(rj, "get_settings", lambda: keyed)
    monkeypatch.setattr(sanity, "get_settings", lambda: keyed)
    env["server"] = JudgeServer()
    return env


def judge(env: dict) -> Path:
    clock = Clock()

    def provider(s) -> GroqProvider:  # noqa: ANN001
        return GroqProvider(
            s,
            transport=httpx.MockTransport(env["server"].handler),
            sleep=lambda _x: None,
            should_retry=retry_allowed,
        )

    backends = rj.JudgeBackends(
        llm=provider, clock=clock, sleep=clock.sleep, logging=lambda _s: None
    )
    argv = ["--file", str(env["dev"]), "--out", str(env["out"]), "--answer-run", ANSWER_RUN]
    rj.main(argv, backends=backends)
    (run_dir,) = [p for p in env["out"].iterdir() if p.name.endswith("_dev_judge")]
    return run_dir


def report(env: dict, run_dir: Path, *console: Path) -> tuple[int, dict, str]:
    argv = [run_dir.name, "--file", str(env["dev"]), "--out", str(env["out"])]
    if console:
        argv += ["--console", *map(str, console)]
    code = sanity.main(argv)
    data = json.loads((run_dir / "sanity.json").read_text(encoding="utf-8"))
    return code, data, (run_dir / "sanity.md").read_text(encoding="utf-8")


def labelled_false(indices: set[int]):  # noqa: ANN201
    """A valid behaviour output with the given sentences labelled non-factual."""

    def respond(request: httpx.Request) -> httpx.Response:
        out = default_behaviour(json.loads(request.content)["messages"][1]["content"])
        for s in out["sentences"]:
            if s["index"] in indices:
                s["sentence_type"] = "not_covered"
        return ok(json.dumps(out))

    return respond


def test_the_report_goes_into_the_judge_run_folder_with_a_complete_table(jenv: dict) -> None:
    run_dir = judge(jenv)
    before = sorted(p.name for p in jenv["out"].rglob("*"))
    code, data, text = report(jenv, run_dir)
    after = sorted(p.name for p in jenv["out"].rglob("*"))
    assert sorted(set(after) - set(before)) == ["sanity.json", "sanity.md"]
    assert (run_dir / "sanity.md").is_file() and (run_dir / "sanity.json").is_file()
    assert data["table_complete"] == {"passed": True, "problems": [], "records": 8}
    g = data["gates"]
    assert g["isolation"]["passed"] and g["isolation"]["inputs"] == 14
    assert g["redaction"]["passed"] and g["retries"]["total"] == 0
    assert g["no_judge_error_or_stopping_400"]["passed"]
    # the fake judge labels every sentence factual: both pure "not covered" sentences fail
    nc = g["not_covered_sentences"]
    assert [(x["id"], x["sentence_index"]) for x in nc["mislabelled"]] == [
        ("d001", 1),
        ("d003", 0),
    ]
    assert code == 1 and not data["passed"]
    for line in ("| S1 | PM-KISAN: The documents do not cover the current rule. [1] |",):
        assert line in text
    assert "| KF1 | Members get 600 coins | present | S0 |" in text
    assert "| Sentence type | makes_factual_claim (derived) |" in text
    assert (
        "| S1 | PM-KISAN: The documents do not cover the current rule. [1] | false | yes "
        "| scheme_fact | true |"
    ) in text
    assert nc["mislabelled"][0]["sentence_type"] == "scheme_fact"


def test_every_gate_passes_when_not_covered_sentences_are_non_factual(jenv: dict) -> None:
    server = jenv["server"]
    server.script[("d001", "behaviour", None)] = [labelled_false({1})]
    server.script[("d003", "behaviour", None)] = [labelled_false({0})]
    code, data, text = report(jenv, judge(jenv))
    assert "| not_covered | false |" in text
    pure = data["gates"]["not_covered_sentences"]["pure"]
    assert [(x["sentence_type"], x["makes_factual_claim"]) for x in pure] == [
        ("not_covered", False)
    ] * 2
    tokens = data["gates"]["tokens_vs_estimate"]
    assert tokens["combined"]["actual"] == 14 * 1600  # 14 calls of 1,200 + 400 tokens
    assert tokens["by_type"]["behaviour"]["calls"] == 6
    assert tokens["by_type"]["citation"]["calls"] == 8
    assert abs(tokens["combined"]["deviation"]) <= 0.40
    assert data["gates"]["completion_tokens"]["max_completion_tokens"] == 400
    assert code == 0 and data["passed"]


def test_retries_judge_errors_and_a_leaked_key_fail_their_gates(jenv: dict) -> None:
    server = jenv["server"]
    for rid in ("d001", "d003", "d004"):
        server.script[(rid, "behaviour", None)] = ["not json"]  # retried, then valid
    server.script[("d002", "behaviour", None)] = ["not json", "not json"]  # judge_error
    run_dir = judge(jenv)
    console = run_dir.parent / "console.txt"
    console.write_text(f"Authorization: Bearer {GROQ_KEY}\n", encoding="utf-8")
    code, data, text = report(jenv, run_dir, console)
    g = data["gates"]
    assert g["retries"]["total"] == 4 and g["retries"]["by_kind"]["other"] == 4
    assert not g["retries"]["passed"]
    assert g["no_judge_error_or_stopping_400"]["judge_error_records"] == ["d002"]
    assert "d002: behaviour call judge_error" in data["table_complete"]["problems"]
    kinds = {h["kind"] for h in g["redaction"]["hits"] if h["file"] == "console.txt"}
    assert {"configured_secret", "groq_key_pattern", "bearer_header"} <= kinds
    assert GROQ_KEY not in text and GROQ_KEY not in json.dumps(data)
    assert code == 1
