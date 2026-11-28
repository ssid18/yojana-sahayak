"""Judge runner end to end (eval/run_judge.py), on a fictional answer run and a scripted
judge behind an in-process transport: artifacts, isolation, the 4,096-token cap, retries,
judge errors, stops and resume, fingerprint refusals, repeat passes, the schema check
and redaction. No API, model, index or real eval file is touched; any other HTTP request
fails the test."""

import json
import shutil
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

import eval.judge_report as jr
import eval.run_judge as rj
from app.llm.provider import GroqProvider
from eval.pacing import retry_allowed
from tests.judge_fakes import (
    ANSWER_RUN,
    GROQ_KEY,
    HEADERS,
    Clock,
    JudgeServer,
    build_env,
    snapshot,
    tpd_429,
    tpm_429,
)


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    real_send = httpx.Client.send

    def send(self: httpx.Client, request: httpx.Request, **kwargs) -> httpx.Response:  # noqa: ANN003
        if not isinstance(self._transport, httpx.MockTransport):
            raise AssertionError("judge tests must not make HTTP requests")
        return real_send(self, request, **kwargs)

    monkeypatch.setattr(httpx.Client, "send", send)


@pytest.fixture
def jenv(settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:  # noqa: ANN001
    keyed = settings.model_copy(update={"groq_api_key": SecretStr(GROQ_KEY)})
    env = build_env(keyed, tmp_path)
    monkeypatch.setattr(rj, "get_settings", lambda: keyed)
    env["settings"] = keyed
    env["server"] = JudgeServer()
    env["slept"] = []
    return env


def backends(env: dict) -> rj.JudgeBackends:
    clock = Clock()

    def provider(s) -> GroqProvider:  # noqa: ANN001
        return GroqProvider(
            s,
            transport=httpx.MockTransport(env["server"].handler),
            sleep=env["slept"].append,
            should_retry=retry_allowed,
        )

    return rj.JudgeBackends(llm=provider, clock=clock, sleep=clock.sleep, logging=lambda _s: None)


def base(env: dict) -> list[str]:
    return ["--file", str(env["dev"]), "--out", str(env["out"])]


def start(env: dict, *extra: str) -> int:
    return rj.main([*base(env), "--answer-run", ANSWER_RUN, *extra], backends=backends(env))


def judge_dirs(env: dict, kind: str = "_dev_judge") -> list[Path]:
    return sorted(p for p in env["out"].iterdir() if p.name.endswith(kind))


def read(run_dir: Path) -> tuple[dict, list[dict], dict]:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    lines = [
        json.loads(x)
        for x in (run_dir / "judgments.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    return run, lines, summary


# ---------------------------------------------------------------- a full run


def test_a_full_run_judges_answered_records_and_never_writes_to_the_answer_run(jenv: dict) -> None:
    before = snapshot(jenv["answer_dir"])
    assert start(jenv) == 0
    assert snapshot(jenv["answer_dir"]) == before  # bytes and modification times
    (run_dir,) = judge_dirs(jenv)
    run, lines, summary = read(run_dir)
    assert run["status"] == "complete" and run["mode"] == "judge"
    assert {x["id"]: x["status"] for x in lines} == {
        "d001": "judged",
        "d002": "judged",
        "d003": "judged",
        "d004": "judged",
        "d005": "code_decided",
        "d006": "judged",
        "d007": "code_decided",
        "d008": "judged",
    }
    # behaviour calls for answered records only; citation calls for cited sentences only
    assert len(jenv["server"].calls("behaviour")) == 6
    assert len(jenv["server"].calls("citation")) == 3 + 1 + 1 + 2 + 1
    bp = summary["behaviour_pass"]
    assert bp["overall"]["failed_ids"] == ["d003", "d006", "d007"]
    by = {k: v["passed"] for k, v in bp["by_decider"].items()}
    assert by == {"code": 1, "judge": 3}
    # d003: the judge put the fact in sentence 0, which carries no citation (E2)
    assert summary["behaviour_pass"]["follow_up"]["n"] == 1
    assert (
        (run_dir / "summary.md")
        .read_text(encoding="utf-8")
        .startswith(f"# Judge run {run['run_id']}")
    )
    spot = json.loads((run_dir / "spot_check.json").read_text(encoding="utf-8"))
    assert spot["answer_run_id"] == ANSWER_RUN and spot["judge_errors"] == []
    assert spot["targeted_h1"] == ["d001", "d002", "d004", "d003", "d005"]


def test_no_excluded_field_reaches_the_recorded_inputs(jenv: dict) -> None:
    assert start(jenv) == 0
    (run_dir,) = judge_dirs(jenv)
    inputs = (run_dir / "inputs.jsonl").read_text(encoding="utf-8")
    sent = json.dumps(jenv["server"].bodies, ensure_ascii=False)
    for text in (inputs, sent):
        assert "SENTINEL" not in text  # discarded output, notes, gold, uncited chunk, ...
    entries = [json.loads(x) for x in inputs.splitlines()]
    assert {(e["id"], e["call"]) for e in entries} >= {("d001", "behaviour"), ("d001", "citation")}
    assert not [e for e in entries if e["id"] in ("d005", "d007")]  # abstained: no input


def test_both_call_types_use_the_judge_model_and_a_4096_token_cap(jenv: dict) -> None:
    assert start(jenv) == 0
    for body in jenv["server"].bodies:
        assert body["model"] == "openai/gpt-oss-20b"
        assert body["max_completion_tokens"] == 4096
        assert (body["temperature"], body["reasoning_effort"]) == (0.0, "medium")
        assert body["response_format"]["json_schema"]["strict"] is True
    (run_dir,) = judge_dirs(jenv)
    run, lines, _ = read(run_dir)
    fp = run["fingerprint"]
    assert fp["judge"]["llm_max_completion_tokens"] == 4096
    assert {c: v["max_completion_tokens"] for c, v in fp["call_types"].items()} == {
        "behaviour": 4096,
        "citation": 4096,
    }
    assert run["pacing"]["output_tokens"] == 4096
    for x in lines:
        for call in x["pacing"]["calls"]:
            assert call["needed_tokens"] == call["estimated_prompt_tokens"] + 4096
    assert jenv["settings"].llm_max_completion_tokens == 2048  # the answer settings
    assert rj.judge_settings(jenv["settings"]).llm_max_completion_tokens == 4096


def test_a_changed_cap_refuses_resume_and_names_the_key(
    jenv: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert start(jenv) == 0
    (run_dir,) = judge_dirs(jenv)
    monkeypatch.setitem(rj.JUDGE_SETTINGS, "llm_max_completion_tokens", 4000)
    resume = [*base(jenv), "--resume", run_dir.name]
    assert rj.main(resume, backends=backends(jenv)) == 1
    err = capsys.readouterr().err
    assert "cannot resume" in err and "call_types.behaviour.max_completion_tokens" in err
    assert "call_types.citation.max_completion_tokens" in err


# ---------------------------------------------------------------- retries and judge errors


def test_a_bad_output_is_retried_once_then_a_judge_error(jenv: dict) -> None:
    server = jenv["server"]
    server.script[("d002", "behaviour", None)] = ["not json"]  # then the default: valid
    server.script[("d001", "behaviour", None)] = ["not json", "still not json"]
    bad = {
        "question_id": "d002",
        "sentence_index": 0,
        "support": "partial",
        "citations": [
            {"chunk_id": "u01", "support": "none"},
            {"chunk_id": "u02", "support": "none"},
        ],
    }
    server.script[("d002", "citation", 0)] = [bad]  # inconsistent, then valid
    assert start(jenv) == 0
    (run_dir,) = judge_dirs(jenv)
    _, lines, summary = read(run_dir)
    by = {x["id"]: x for x in lines}
    d2 = by["d002"]["behaviour_call"]
    assert d2["outcome"] == "valid" and len(d2["attempts"]) == 2
    assert "not valid JSON" in d2["attempts"][0]["problems"][0]
    retry = [
        b for b in server.calls("behaviour") if "Record ID: d002" in b["messages"][1]["content"]
    ][1]
    assert retry["messages"][-1]["content"].startswith("Your previous output was rejected")
    assert by["d001"]["behaviour_call"]["outcome"] == "judge_error"
    cite = by["d002"]["citation_calls"][0]
    assert cite["outcome"] == "valid" and cite["attempts"][0]["consistency"] is True
    je = summary["judge_errors"]
    assert je["behaviour"]["judge_errors"] == 1 and je["citation"]["consistency_retries"] == 1
    assert summary["behaviour_pass"]["overall"]["not_scored"] == ["d001"]
    spot = json.loads((run_dir / "spot_check.json").read_text(encoding="utf-8"))
    assert spot["judge_errors"] == ["d001"]  # judge errors join the §6 sample


# ---------------------------------------------------------------- stops and resume


def test_a_daily_limit_stops_at_once_and_resume_completes(
    jenv: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    jenv["server"].script[("d002", "behaviour", None)] = [tpd_429]
    assert start(jenv) == rj.EXIT_STOPPED
    assert jenv["slept"] == []  # not retried
    (run_dir,) = judge_dirs(jenv)
    run, lines, _ = read(run_dir)
    assert run["status"] == "partial" and run["status_reason"].startswith("daily limit")
    assert run["provider_try_again_at"].endswith("+00:00")
    assert [(x["id"], x["status"]) for x in lines] == [("d001", "judged"), ("d002", "error")]
    assert "Stopped: daily limit" in capsys.readouterr().err
    resume = [*base(jenv), "--resume", run_dir.name]
    assert rj.main(resume, backends=backends(jenv)) == 0
    run, lines, _ = read(run_dir)
    assert run["status"] == "complete" and len(run["segments"]) == 2
    final = [x["id"] for x in lines if x["status"] != "error"]
    assert sorted(final) == sorted(set(final))  # never a second non-error line
    assert run["segments"][0]["fingerprint_sha256"] == run["segments"][1]["fingerprint_sha256"]
    texts = "".join(p.read_text(encoding="utf-8") for p in run_dir.iterdir())
    assert "org_01abcdefgh23" not in texts and GROQ_KEY not in texts and "gsk_ZZZ" not in texts


def test_a_persistent_per_minute_429_stops_the_run(jenv: dict) -> None:
    jenv["server"].script[("d001", "behaviour", None)] = [tpm_429] * 4
    assert start(jenv) == rj.EXIT_STOPPED
    assert jenv["slept"] == [2.0, 2.0, 2.0]
    run, lines, _ = read(judge_dirs(jenv)[0])
    assert run["status_reason"].startswith("persistent HTTP 429")
    assert lines[0]["status"] == "error"


def test_resume_drops_a_half_written_last_line(jenv: dict) -> None:
    assert start(jenv) == 0
    (run_dir,) = judge_dirs(jenv)
    path = run_dir / "judgments.jsonl"
    complete = path.read_bytes()
    path.write_bytes(complete + b'{"id": "d0')
    assert rj.main([*base(jenv), "--resume", run_dir.name], backends=backends(jenv)) == 0
    assert path.read_bytes() == complete
    run, _, _ = read(run_dir)
    assert run["repairs"][-1]["dropped_incomplete_line_bytes"] == 10


@pytest.mark.parametrize("what", ["answer_results", "chunk_file", "prompt"])
def test_resume_refuses_when_inputs_changed(
    jenv: dict,
    what: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert start(jenv) == 0
    (run_dir,) = judge_dirs(jenv)
    if what == "answer_results":
        results = jenv["answer_dir"] / "results.jsonl"
        results.write_bytes(results.read_bytes().replace(b'"wall": 2.0', b'"wall": 3.0', 1))
        expected = "answer_run.files.results.jsonl"
    elif what == "chunk_file":
        from ingestion.embed_index import chunks_path

        path = chunks_path(jenv["settings"].processed_dir / "doc_urban" / "v1")
        path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
        expected = "chunk files differ"
    else:
        prompts = tmp_path / "prompts"
        shutil.copytree(rj.PROMPT_DIR, prompts)
        (prompts / "judge_behaviour_v1.md").write_text("Changed.", encoding="utf-8")
        monkeypatch.setattr(rj, "PROMPT_DIR", prompts)
        expected = "call_types.behaviour.prompt_sha256"
    assert rj.main([*base(jenv), "--resume", run_dir.name], backends=backends(jenv)) == 1
    assert expected in capsys.readouterr().err


def test_summarize_rebuilds_the_same_bytes_and_touches_nothing_else(jenv: dict) -> None:
    assert start(jenv) == 0
    (run_dir,) = judge_dirs(jenv)
    before = {p.name: p.read_bytes() for p in run_dir.iterdir()}
    for _ in range(2):
        assert rj.main([*base(jenv), "--summarize", run_dir.name]) == 0
        assert {p.name: p.read_bytes() for p in run_dir.iterdir()} == before
    assert jenv["server"].bodies.__len__() == 14  # no call made by --summarize


def test_the_report_has_every_required_section(jenv: dict) -> None:
    assert start(jenv) == 0
    (run_dir,) = judge_dirs(jenv)
    md = (run_dir / "summary.md").read_text(encoding="utf-8")
    for heading in (
        "**Reliability (human agreement, SCORING §6): not yet assessed.**",
        "## Behaviour pass (SCORING §2)",
        "## Secondary strict pass (pass and every factual sentence fully supported)",
        "## Key-fact accuracy",
        "## Citation precision ((sentence, citation) pairs, SCORING §4)",
        "| factual sentences |",
        "| non-factual (H3) |",
        "## Human agreement (SCORING §6)",
        "Supplementary types (never decide the status):",
        "### Flagged disagreements (supplementary)",
        "## Targeted check (not random)",
        "### H3: confirmed (code)",
        "descriptive only; does not decide H5",
        "Directional only (n = 10).",
        "> Confirmed / refuted by: Operational `near_cap` (>= 1,639 tokens)",
    ):
        assert heading in md, heading
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["agreement"]["max_n"]["premise_corrected"] == {"dev": 1, "run": 1}
    assert summary["agreement"]["answer_run_sample_matches"] in (True, False)
    assert "H1" not in summary["hypotheses"]  # its records are not all in this fake run


def test_judge_metrics_are_labelled_until_the_judge_is_human_validated(jenv: dict) -> None:
    assert start(jenv) == 0
    (run_dir,) = judge_dirs(jenv)
    md = (run_dir / "summary.md").read_text(encoding="utf-8")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["validation"] == {
        "judge_metrics": "LLM judge only, not human-validated",
        "human_validation_deferred": None,
        "targeted_h1_dropped": False,
    }
    assert "Every judge-based metric below is LLM judge only, not human-validated." in md
    assert "deferred" not in md and "Dropped for this run" not in md
    label = "_LLM judge only, not human-validated._"
    for heading in (
        "## Secondary strict pass (pass and every factual sentence fully supported)",
        "## Key-fact accuracy",
        "## Citation precision ((sentence, citation) pairs, SCORING §4)",
        "## must_not_contain",
    ):
        assert f"{heading}\n\n{label}\n" in md, heading
    assert (
        "## Behaviour pass (SCORING §2)\n\n_LLM judge only, not human-validated (records "
        "decided by code use no judge label)._"
    ) in md
    for line in (
        "- Status decided by code; judge labels appear only as evidence (LLM judge only, "
        "not human-validated).",  # H3
        "- Status uses no judge label.",  # H5
        "- Status rests on LLM judge labels (LLM judge only, not human-validated).",  # H6
    ):
        assert line in md, line
    assert {k: h["judge_dependence"] for k, h in summary["hypotheses"].items()} == {
        "H3": "code",
        "H5": "none",
        "H6": "judge",
    }

    reliable = summary | {
        "agreement": summary["agreement"] | {"status": "reliable"},
        "validation": summary["validation"] | {"judge_metrics": "human-validated"},
    }
    text = jr.render(reliable)
    assert "not human-validated" not in text
    assert "- Status rests on LLM judge labels." in text


def test_summarize_refuses_when_the_answer_run_changed(
    jenv: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    assert start(jenv) == 0
    (run_dir,) = judge_dirs(jenv)
    summary = (run_dir / "summary.json").read_bytes()
    spot = jenv["answer_dir"] / "spot_check.json"
    spot.write_text(spot.read_text(encoding="utf-8") + " ", encoding="utf-8")
    assert rj.main([*base(jenv), "--summarize", run_dir.name]) == 1
    assert "files differ" in capsys.readouterr().err
    assert (run_dir / "summary.json").read_bytes() == summary


# ---------------------------------------------------------------- repeat pass


def test_a_repeat_pass_compares_against_the_original_and_writes_its_own_folder(jenv: dict) -> None:
    assert start(jenv) == 0
    (original,) = judge_dirs(jenv)
    before = {p.name: p.read_bytes() for p in original.iterdir()}
    argv = [*base(jenv), "--repeat-of", original.name, "--ids", "d002,d004"]
    assert rj.main(argv, backends=backends(jenv)) == 0
    assert {p.name: p.read_bytes() for p in original.iterdir()} == before
    (repeat,) = judge_dirs(jenv, "_dev_judge_repeat")
    run, lines, summary = read(repeat)
    assert run["repeat_of"] == original.name and run["fingerprint"]["pass_type"] == "repeat"
    assert [x["id"] for x in lines] == ["d002", "d004"]
    sc = summary["self_consistency"]
    assert sc["ids"] == ["d002", "d004"]
    assert all(v["a"] == v["n"] for v in sc["per_type"].values())
    assert sc["per_type"]["key_fact"]["n"] == 4


def test_a_repeat_pass_refuses_a_changed_fingerprint(
    jenv: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert start(jenv) == 0
    (original,) = judge_dirs(jenv)
    monkeypatch.setitem(rj.JUDGE_SETTINGS, "llm_reasoning_effort", "low")
    argv = [*base(jenv), "--repeat-of", original.name, "--ids", "d002"]
    assert rj.main(argv, backends=backends(jenv)) == 1
    assert "cannot repeat" in capsys.readouterr().err
    assert judge_dirs(jenv, "_dev_judge_repeat") == []


# ---------------------------------------------------------------- schema check and CLI


def test_the_schema_check_passes_on_valid_outputs(jenv: dict) -> None:
    argv = ["--schema-check", "--out", str(jenv["out"])]
    assert rj.main(argv, backends=backends(jenv)) == 0
    assert len(jenv["server"].bodies) == 2
    (report_path,) = (jenv["out"] / "judge_schema_check").iterdir()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["passed"] is True and report["max_completion_tokens"] == 4096
    assert all(all(c["checks"].values()) for c in report["calls"].values())


def test_the_schema_check_fails_on_a_bad_output(jenv: dict) -> None:
    jenv["server"].script[("d000", "citation", 0)] = ["not json"]
    argv = ["--schema-check", "--out", str(jenv["out"])]
    assert rj.main(argv, backends=backends(jenv)) == 1


@pytest.mark.parametrize(
    "argv",
    [
        ["--answer-run", "20261108T000000Z_test_full"],  # dev runs only
        ["--resume", "20261108T000000Z_dev_judge", "--ids", "d001"],
        ["--repeat-of", "20261108T000000Z_dev_judge"],  # needs --ids
        [],
    ],
)
def test_bad_arguments_are_refused(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        rj.main(argv)


def test_an_incomplete_answer_run_is_refused(
    jenv: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    path = jenv["answer_dir"] / "run.json"
    run = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(run | {"status": "partial"}), encoding="utf-8")
    assert start(jenv) == 1
    assert "is not complete" in capsys.readouterr().err
    assert judge_dirs(jenv) == []


# ---------------------------------------------------------------- provider 400s and judge-error stop

SECRET_400 = ("SECRET_MESSAGE_TEXT", "SECRET_FAILED_GENERATION")


def bad_request(code: object = "json_validate_failed"):  # noqa: ANN201
    """A Groq-style 400; its message and failed generation must never be kept."""

    def respond(request: httpx.Request) -> httpx.Response:
        error = {"message": "Failed to validate JSON. SECRET_MESSAGE_TEXT"}
        error |= {"type": "invalid_request_error", "failed_generation": "SECRET_FAILED_GENERATION"}
        if code is not None:
            error["code"] = code
        return httpx.Response(400, json={"error": error}, headers=HEADERS)

    return respond


def all_text(run_dir: Path) -> str:
    return "".join(p.read_text(encoding="utf-8") for p in run_dir.iterdir())


def test_a_schema_rejection_is_retried_with_feedback_then_a_judge_error(
    jenv: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    server = jenv["server"]
    server.script[("d002", "behaviour", None)] = [bad_request()]  # then valid
    server.script[("d002", "citation", 0)] = [bad_request(), bad_request()]
    assert start(jenv) == 0
    (run_dir,) = judge_dirs(jenv)
    run, lines, summary = read(run_dir)
    assert run["status"] == "complete"
    d2 = {x["id"]: x for x in lines}["d002"]
    b = d2["behaviour_call"]
    assert b["outcome"] == "valid"
    assert [a["error_code"] for a in b["attempts"]] == ["json_validate_failed", None]
    assert b["attempts"][0]["completion_tokens"] is None
    assert "did not match the required schema" in b["attempts"][0]["problems"][0]
    first, retry = [
        x for x in server.calls("behaviour") if "Record ID: d002" in x["messages"][1]["content"]
    ]
    assert retry["messages"][:2] == first["messages"]
    assert [m["role"] for m in retry["messages"]] == ["system", "user", "user"]  # no output to show
    assert retry["messages"][-1]["content"].startswith("Your previous output was rejected")
    cite = d2["citation_calls"][0]
    assert cite["outcome"] == "judge_error" and len(cite["attempts"]) == 2
    assert d2["pacing"]["calls"][0]["error"]["error_code"] == "json_validate_failed"
    je = summary["judge_errors"]
    assert je["behaviour"]["schema_rejections"] == 1 and je["citation"]["schema_rejections"] == 1
    assert je["records"]["with_judge_error"] == ["d002"]
    texts = all_text(run_dir) + "".join(capsys.readouterr())
    assert not any(s in texts for s in SECRET_400)


@pytest.mark.parametrize(
    ("code", "kept"), [("model_terminated", "model_terminated"), (None, None), ("Bad-Code", None)]
)
def test_any_other_400_stops_the_run_at_once(
    jenv: dict, capsys: pytest.CaptureFixture[str], code: object, kept: str | None
) -> None:
    jenv["server"].script[("d002", "behaviour", None)] = [bad_request(code)]
    assert start(jenv) == rj.EXIT_STOPPED
    (run_dir,) = judge_dirs(jenv)
    run, lines, _ = read(run_dir)
    assert [(x["id"], x["status"]) for x in lines] == [("d001", "judged"), ("d002", "error")]
    error = lines[1]["error"]
    assert (error["http_status"], error.get("error_code"), error["attempts"]) == (400, kept, 1)
    assert run["status"] == "partial"
    assert run["status_reason"].startswith("non-retryable HTTP 400 request error")
    assert run["status_reason"].endswith("on d002")
    err = capsys.readouterr().err
    assert "Stopped: non-retryable HTTP 400" in err and not any(s in err for s in SECRET_400)
    assert not any(s in all_text(run_dir) for s in SECRET_400)


def test_the_run_stops_once_enough_records_have_a_judge_error(jenv: dict) -> None:
    server = jenv["server"]
    server.script[("d001", "behaviour", None)] = ["not json", "not json"]
    server.script[("d002", "behaviour", None)] = [tpd_429]  # a daily-limit stop first
    assert start(jenv, "--stop-after-judge-errors", "2") == rj.EXIT_STOPPED
    (run_dir,) = judge_dirs(jenv)
    run, _, _ = read(run_dir)
    assert run["pacing"]["stop_after_judge_errors"] == 2
    assert run["status_reason"].startswith("daily limit")
    # the earlier segment's judge error counts after a resume
    server.script[("d003", "behaviour", None)] = ["not json", "not json"]
    resume = [*base(jenv), "--resume", run_dir.name, "--stop-after-judge-errors", "2"]
    assert rj.main(resume, backends=backends(jenv)) == rj.EXIT_STOPPED
    run, lines, _ = read(run_dir)
    assert [x["id"] for x in lines if x["status"] != "error"] == ["d001", "d002", "d003"]
    assert run["status_reason"] == (
        "judge errors: 2/6 records needing the judge have a judge_error (stop at 2): d001, d003"
    )


def test_the_default_judge_error_stop_is_four_records(jenv: dict) -> None:
    assert start(jenv) == 0
    run, _, _ = read(judge_dirs(jenv)[0])
    assert run["pacing"]["stop_after_judge_errors"] == rj.DEFAULT_STOP_AFTER_JUDGE_ERRORS == 4
