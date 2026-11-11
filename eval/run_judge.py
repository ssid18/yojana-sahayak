"""Judge runner (Step 5d): labels an accepted full-mode answer run with the judge model,
then scores it in code (eval/SCORING.md §2, §4-§6 with the 2026-11-09 amendment).

    uv run python -m eval.run_judge --schema-check                         # 2 requests
    uv run python -m eval.run_judge --answer-run <ANSWER_RUN_ID> --ids d054,d002
    uv run python -m eval.run_judge --answer-run <ANSWER_RUN_ID>          # every record
    uv run python -m eval.run_judge --resume <JUDGE_RUN_ID>
    uv run python -m eval.run_judge --summarize <JUDGE_RUN_ID>             # no model
    uv run python -m eval.run_judge --repeat-of <JUDGE_RUN_ID> --ids d054,d002

Dev split only. The judge model is openai/gpt-oss-20b (temperature 0, reasoning medium,
4,096 max completion tokens for both call types) through a copy of the app settings; the
answer model's settings are not touched. Per answered record: one behaviour call, then
one citation call per sentence that carries a citation (eval.judge_input builds what the
judge sees; eval.judge_schema checks what it returns). A call whose output fails the
checks is retried once with the problems listed, then recorded as `judge_error`.
Abstained records make no call: code decides them.

The answer run is read-only input. Its run.json, results.jsonl and spot_check.json, the
dataset and the chunk files are hashed into the judge fingerprint and checked against the
answer run's own record at every start and resume; any difference refuses the run.
Nothing is ever written to the answer run's folder.

Judge run folder (eval/reports/<ts>_dev_judge/, or ..._dev_judge_repeat for a repeat):
- run.json: links to the answer run, the judge fingerprint (model settings, call types,
  prompt and schema hashes, code hash, chunk hashes, selection, pass type), status,
  segments with usage, mask counts, `provider_try_again_at`, repairs;
- judgments.jsonl: one line per record, written once all its calls have finished;
- inputs.jsonl: the exact messages of every call with their sha256 (the human spot-check
  shows these, never the judge's labels);
- spot_check.json: the SCORING §6 sample (keyed on the answer run id, checked against the
  answer run's own file), the targeted staleness records, judge errors;
- summary.json, summary.md: rebuilt from the files above (also by --summarize).

Stops, resume and redaction work as in eval/run_eval.py: a daily-limit 429 stops at once
(exit 3, `provider_try_again_at`), a persistent per-minute 429 or N provider errors in a
row stop the run, Ctrl-C finishes the current record; --resume re-runs records without a
line or whose last line is a provider error. Judge-specific:
- an HTTP 400 with Groq's code `json_validate_failed` (the provider rejected the output
  against the schema) is an invalid output, not a provider error: one retry with
  feedback, then `judge_error`. Only the code is kept, never the message or the failed
  generation;
- any other HTTP 400 is a non-retryable request error: the record gets an error line and
  the run stops at once;
- the run stops once --stop-after-judge-errors records (default 4: more than 5% of the
  77 records the dev answer run sends to the judge) have a `judge_error`, counted over
  the whole run including earlier segments. A repeat pass must have the original run's
fingerprint apart from the selection and pass type, or it refuses.
"""

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from app.config import PROJECT_ROOT, Settings, get_settings
from app.llm.provider import LLMError
from eval.dataset import EvalQuestion, authorize_split
from eval.judge_input import (
    PROMPT_DIR,
    PROMPT_FILES,
    PROMPT_VERSION,
    ChunkHashMismatch,
    JudgeView,
    behaviour_messages,
    build_view,
    chunk_loader,
    citation_messages,
    cited_sentences,
    load_prompt,
    messages_sha256,
    verify_chunk_files,
)
from eval.judge_report import PILOT_ANSWER_RUN, TARGETED_H1, build_summary, render
from eval.judge_schema import (
    BEHAVIOUR_SCHEMA,
    BEHAVIOUR_SCHEMA_NAME,
    CITATION_SCHEMA,
    CITATION_SCHEMA_NAME,
    BehaviourJudgment,
    CitationJudgment,
    Problem,
    applicable_fields,
    check_behaviour,
    check_citation,
    feedback,
    parse,
    schema_sha256,
)
from eval.pacing import (
    Limits,
    PacedLLM,
    Pacer,
    StopRequested,
    describe_error,
    sanitize_provider_error,
    try_again_in,
)
from eval.run_eval import (
    DAILY_STOP_MESSAGE,
    MASKS,
    REPORTS_DIR,
    RUN_FILE,
    RUN_ID,
    RunError,
    _git_commit,
    _now,
    _sha256_bytes,
    _sha256_file,
    _sha256_source,
    _utc_in,
    append_result,
    code_fingerprint,
    current_documents,
    end_segment,
    fingerprint_diff,
    graceful_interrupt,
    in_spot_check,
    load_results,
    make_llm,
    new_run_dir,
    parse_lines,
    replace_file,
    safe_text,
    say,
    setup_logging,
    start_segment,
    write_json,
    write_run,
)

JUDGE_MODEL = "openai/gpt-oss-20b"
MAX_COMPLETION_TOKENS = 4096  # judge only, both call types
JUDGE_SETTINGS = {
    "groq_model": JUDGE_MODEL,
    "llm_temperature": 0.0,
    "llm_reasoning_effort": "medium",
    "llm_max_completion_tokens": MAX_COMPLETION_TOKENS,
    "llm_max_retries": 3,
}
JUDGE_FINGERPRINT_SETTINGS = (
    "llm_provider",
    "groq_model",
    "llm_temperature",
    "llm_reasoning_effort",
    "llm_max_completion_tokens",
    "llm_max_retries",
)
CALL_TYPES = ("behaviour", "citation")
SCHEMAS = {"behaviour": BEHAVIOUR_SCHEMA, "citation": CITATION_SCHEMA}
JUDGMENTS, INPUTS = "judgments.jsonl", "inputs.jsonl"
SUMMARY_JSON, SUMMARY_MD, SPOT_CHECK = "summary.json", "summary.md", "spot_check.json"
ANSWER_RUN_FILES = ("run.json", "results.jsonl", "spot_check.json")
PASS_FULL, PASS_REPEAT = "full", "repeat"
MODE_JUDGE, MODE_REPEAT = "judge", "judge_repeat"
SCHEMA_CHECK_DIR = "judge_schema_check"
DEFAULT_TPM, DEFAULT_RPD, DEFAULT_STOP_AFTER_ERRORS = 8000, 1000, 3
DEFAULT_STOP_AFTER_JUDGE_ERRORS = 4  # records with a judge_error
EXIT_STOPPED = 3
SCHEMA_REJECTED = "json_validate_failed"  # Groq: the output failed the strict schema
SCHEMA_REJECTED_PROBLEM = Problem(
    "format", "the provider rejected the output because it did not match the required schema"
)


def judge_settings(settings: Settings) -> Settings:
    """A copy of the app settings with the judge's model settings; nothing else changes."""
    return settings.model_copy(update=JUDGE_SETTINGS)


def prompt_sha256(call: str) -> str:
    return _sha256_source(PROMPT_DIR / PROMPT_FILES[call])


def judge_fingerprint(
    js: Settings,
    *,
    pass_type: str,
    selection: list[str],
    answer_run: dict,
    answer_files: dict[str, str],
) -> dict:
    """Everything that can change a label. No date: a resume never changes it."""
    return {
        "pass_type": pass_type,
        "split": "dev",
        "selection": selection,
        "answer_run": {
            "run_id": answer_run["run_id"],
            "fingerprint_sha256": answer_run["fingerprint_sha256"],
            "files": answer_files,
        },
        "dataset_sha256": answer_run["fingerprint"]["dataset_sha256"],
        "chunks": {
            doc: {"version": d["version"], "chunks_sha256": d["chunks_sha256"]}
            for doc, d in answer_run["fingerprint"]["index"]["documents"].items()
        },
        "judge": {key: getattr(js, key) for key in JUDGE_FINGERPRINT_SETTINGS},
        "prompt_version": PROMPT_VERSION,
        "call_types": {
            call: {
                "max_completion_tokens": js.llm_max_completion_tokens,
                "prompt_sha256": prompt_sha256(call),
                "schema_sha256": schema_sha256(SCHEMAS[call]),
            }
            for call in CALL_TYPES
        },
        "code_sha256": code_fingerprint(),
    }


def comparable(fp: dict) -> dict:
    """A fingerprint without the parts a repeat pass may change."""
    return {k: v for k, v in fp.items() if k not in ("pass_type", "selection")}


# ---------------------------------------------------------------- answer run (read-only)


@dataclass
class AnswerRun:
    run_dir: Path
    run: dict
    rows: dict[str, dict]
    files: dict[str, str]
    spot_ids: list[str]


def load_answer_run(out_root: Path, run_id: str) -> AnswerRun:
    """Read the answer run's files once; nothing is ever written there."""
    run_dir = out_root / run_id
    path = run_dir / RUN_FILE
    if not path.is_file():
        raise RunError(f"no answer run at {run_dir}")
    run = json.loads(path.read_text(encoding="utf-8"))
    if run.get("mode") != "full" or run.get("split") != "dev":
        raise RunError(f"{run_id} is not a full-mode dev answer run")
    if run.get("status") != "complete":
        raise RunError(f"answer run {run_id} is not complete ({run.get('status')})")
    rows, _, partial = load_results(run_dir / "results.jsonl")
    if partial:
        raise RunError(f"answer run {run_id} has an incomplete last results line")
    errors = [i for i, r in rows.items() if r["status"] == "error"]
    if errors:
        raise RunError(f"answer run {run_id} has provider-error records: {', '.join(errors)}")
    spot = json.loads((run_dir / "spot_check.json").read_text(encoding="utf-8"))
    return AnswerRun(
        run_dir=run_dir,
        run=run,
        rows=rows,
        files={name: _sha256_file(run_dir / name) for name in ANSWER_RUN_FILES},
        spot_ids=[e["id"] for e in spot["entries"]],
    )


def load_dataset(path: Path, expected_sha256: str) -> dict[str, EvalQuestion]:
    data = path.read_bytes()
    if _sha256_bytes(data) != expected_sha256:
        raise RunError("the dataset differs from the one the answer run used")
    records = [
        EvalQuestion.model_validate_json(line)
        for line in data.decode("utf-8").splitlines()
        if line.strip()
    ]
    return {r.id: r for r in records}


def load_chunks(settings: Settings, answer_run: dict) -> Callable:
    """Check every chunk file against the answer run's hashes, then load them."""
    from eval.dataset import current_chunks

    try:
        verify_chunk_files(
            current_documents(settings), answer_run["fingerprint"]["index"]["documents"]
        )
    except ChunkHashMismatch as exc:
        raise RunError(str(exc)) from None
    chunks, _ = current_chunks(settings)
    return chunk_loader(chunks)


# ---------------------------------------------------------------- one record


def applicable_for(row: dict) -> tuple:
    answer = row["answer"]
    factual = sum(1 for s in answer["sentences"] if s["is_factual"])
    return applicable_fields(row["expected_behaviour"], bool(answer["notices"]), factual)


def call_with_retry(
    llm: object, messages: list[dict], call: str, check: Callable[[object], list]
) -> dict:
    """One judge call with at most one retry; the outcome is `valid` or `judge_error`.
    A provider error (LLMError) propagates: the record then gets an error line. The one
    exception is Groq's `json_validate_failed` 400: an invalid output like any other, so
    it counts as an attempt and is retried with feedback (there is no output to show)."""
    model = BehaviourJudgment if call == "behaviour" else CitationJudgment
    name = BEHAVIOUR_SCHEMA_NAME if call == "behaviour" else CITATION_SCHEMA_NAME
    attempts, sent = [], list(messages)
    for number in (1, 2):
        try:
            response = llm.complete_json(sent, SCHEMAS[call], name)
        except LLMError as exc:
            if exc.code != SCHEMA_REJECTED:
                raise
            problems = [SCHEMA_REJECTED_PROBLEM]
            attempts.append(
                {
                    "number": number,
                    "finish_reason": None,
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "reasoning_tokens": None,
                    "error_code": SCHEMA_REJECTED,
                    "problems": [p.message for p in problems],
                    "consistency": False,
                    "output": None,
                }
            )
            if number == 1:
                sent = [*sent, {"role": "user", "content": feedback(problems)}]
            continue
        out, problems = parse(response.content, model)
        if out is not None:
            problems = check(out)
        attempts.append(
            {
                "number": number,
                "finish_reason": response.finish_reason,
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "reasoning_tokens": response.reasoning_tokens,
                "error_code": None,
                "problems": [p.message for p in problems],
                "consistency": any(p.kind == "consistency" for p in problems),
                "output": out.model_dump(mode="json") if out is not None and problems else None,
            }
        )
        if not problems:
            return {"outcome": "valid", "output": out.model_dump(mode="json"), "attempts": attempts}
        if number == 1:
            sent = [
                *sent,
                {"role": "assistant", "content": response.content},
                {"role": "user", "content": feedback(problems)},
            ]
    return {"outcome": "judge_error", "output": None, "attempts": attempts}


def has_judge_error(line: dict) -> bool:
    return line.get("status") == "judged" and (
        line["behaviour_call"]["outcome"] == "judge_error"
        or any(c["outcome"] == "judge_error" for c in line["citation_calls"])
    )


@dataclass
class Context:
    settings: Settings  # the judge's settings
    records: dict[str, EvalQuestion]
    answer: AnswerRun
    load: Callable
    prompts: dict[str, str]
    secrets: list[str]


def judge_record(ctx: Context, rid: str, llm: object, inputs: Path) -> dict:
    """Every call for one answered record; raises LLMError on a provider error."""
    row = ctx.answer.rows[rid]
    view: JudgeView = build_view(ctx.records[rid], row["answer"], applicable_for(row))
    texts = [s.text for s in view.sentences]

    def record_input(call: str, messages: list[dict], sentence: int | None) -> str:
        sha = messages_sha256(messages)
        entry = {"id": rid, "call": call, "sentence_index": sentence, "sha256": sha}
        append_result(inputs, entry | {"messages": messages}, ctx.secrets)
        return sha

    messages = behaviour_messages(view, ctx.prompts["behaviour"])
    sha = record_input("behaviour", messages, None)
    behaviour = call_with_retry(
        llm,
        messages,
        "behaviour",
        lambda out: check_behaviour(
            out,
            question_id=rid,
            key_facts=len(view.key_facts),
            must_not_contain=len(view.must_not_contain),
            sentence_texts=texts,
            applicable=view.applicable,
        ),
    ) | {"input_sha256": sha}
    citations = []
    for sentence in cited_sentences(view):
        messages = citation_messages(view, sentence.index, ctx.load, ctx.prompts["citation"])
        sha = record_input("citation", messages, sentence.index)
        result = call_with_retry(
            llm,
            messages,
            "citation",
            lambda out, s=sentence: check_citation(
                out, question_id=rid, sentence_index=s.index, chunk_ids=list(s.chunk_ids)
            ),
        )
        citations.append(
            {"sentence_index": sentence.index, "chunk_ids": list(sentence.chunk_ids)}
            | result
            | {"input_sha256": sha}
        )
    return {"behaviour_call": behaviour, "citation_calls": citations}


def requests_needed(row: dict) -> int:
    """The most requests a record can use: each call and its one retry."""
    if row["status"] != "answered":
        return 0
    return 2 * (1 + sum(1 for s in row["answer"]["sentences"] if s["chunk_ids"]))


# ---------------------------------------------------------------- run


@dataclass(frozen=True)
class JudgeBackends:
    """Factories for the LLM, logging and clock; tests replace them."""

    llm: Callable[[Settings], object] = make_llm
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    logging: Callable[[Settings], None] = setup_logging


def run_records(
    todo: list[str],
    ctx: Context,
    llm_inner: object,
    limits: Limits,
    stop_after_errors: int,
    backends: JudgeBackends,
    run: dict,
    run_dir: Path,
    meter: dict,
    stops: dict | None = None,
) -> tuple[int, str | None, list[str]]:
    """`stops`: `judge_errors`, how many records with a judge_error stop the run, and
    `judge_error_ids`, the records that already have one (earlier segments)."""
    stops = stops or {}
    judge_error_ids = set(stops.get("judge_error_ids") or ())
    judge_error_limit = stops.get("judge_errors") or DEFAULT_STOP_AFTER_JUDGE_ERRORS
    needs_judge = sum(
        1 for i in run["fingerprint"]["selection"] if ctx.answer.rows[i]["status"] == "answered"
    )
    with graceful_interrupt() as interrupt:
        pacer = Pacer(
            limits, clock=backends.clock, sleep=backends.sleep, should_stop=interrupt.requested
        )
        llm = PacedLLM(
            llm_inner, pacer, max_retries=ctx.settings.llm_max_retries, keep_error_code=True
        )
        meter |= {"llm": llm, "pacer": pacer}
        errors_in_row = 0
        for n, rid in enumerate(todo, 1):
            if interrupt.requested():
                return 130, "interrupted", ["Stopped: interrupted"]
            row = ctx.answer.rows[rid]
            line: dict = {"id": rid, "status": None, "error": None}
            if row["status"] != "answered":
                line |= {"status": "code_decided", "behaviour_call": None, "citation_calls": []}
                line["pacing"] = {"calls": [], "requests": 0, "wait_s": 0.0}
            else:
                stop = pacer.budget_stop(requests_needed(row))
                if stop:
                    return (
                        EXIT_STOPPED,
                        f"request budget: {stop}",
                        [f"Stopped: request budget: {stop}"],
                    )
                llm.start_record()
                try:
                    line |= {"status": "judged", **judge_record(ctx, rid, llm, run_dir / INPUTS)}
                except StopRequested:
                    return 130, "interrupted", ["Stopped: interrupted"]
                except LLMError:
                    calls = llm.usage()["calls"]
                    failed = [c["error"] for c in calls if c["error"]]
                    line |= {
                        "status": "error",
                        "error": failed[-1] if failed else None,
                        "behaviour_call": None,
                        "citation_calls": [],
                    }
                line["pacing"] = llm.usage()
            line["completed_at"] = _now()
            append_result(run_dir / JUDGMENTS, line, ctx.secrets)
            failed = f": {describe_error(line['error'])}" if line["error"] else ""
            say(f"[{n}/{len(todo)}] {rid} {line['status']}{failed}")
            if llm.daily_limited:
                info = llm.daily_limited
                run["provider_try_again_at"] = _utc_in(try_again_in(info))
                return (
                    EXIT_STOPPED,
                    f"daily limit: {describe_error(info)}",
                    [
                        DAILY_STOP_MESSAGE,
                        f"Detail: {describe_error(info)}",
                        "Provider try-again time (Groq's, UTC; not a resume time): "
                        + (run["provider_try_again_at"] or "not stated"),
                    ],
                )
            if llm.rate_limited:
                reason = f"persistent {describe_error(llm.rate_limited)}"
                return EXIT_STOPPED, reason, [f"Stopped: {reason}"]
            if line["status"] == "error" and (line["error"] or {}).get("http_status") == 400:
                reason = f"non-retryable {describe_error(line['error'])} on {rid}"
                return EXIT_STOPPED, reason, [f"Stopped: {reason}"]
            if has_judge_error(line):
                judge_error_ids.add(rid)
                if len(judge_error_ids) >= judge_error_limit:
                    reason = (
                        f"judge errors: {len(judge_error_ids)}/{needs_judge} records needing "
                        f"the judge have a judge_error (stop at {judge_error_limit}): "
                        f"{', '.join(sorted(judge_error_ids))}"
                    )
                    return EXIT_STOPPED, reason, [f"Stopped: {reason}"]
            errors_in_row = errors_in_row + 1 if line["status"] == "error" else 0
            if errors_in_row >= stop_after_errors:
                reason = f"{errors_in_row} provider errors in a row"
                return EXIT_STOPPED, reason, [f"Stopped: {reason}"]
    return 0, None, []


def spot_check_data(
    run: dict, answer: AnswerRun, lines: dict[str, dict], previous: dict | None
) -> dict:
    """The judge run's own §6 sample: fixed at creation; judge errors added as found."""
    selection = run["fingerprint"]["selection"]
    sample = (previous or {}).get("sample")
    if sample is None:
        sample = [
            i
            for i in selection
            if answer.rows[i]["status"] == "answered" and in_spot_check(answer.run["run_id"], i)
        ]
    errors = sorted(line["id"] for line in lines.values() if has_judge_error(line))
    disagreements = []
    for rid, line in sorted(lines.items()):
        call = line.get("behaviour_call")
        code = (
            (answer.rows[rid].get("provisional") or {}).get("abstention", {}).get("classification")
        )
        if call and call["outcome"] == "valid" and code in ("abstention", "non_abstention"):
            judged = call["output"]["abstention_classification"]
            if judged != "not_applicable" and judged != code:
                disagreements.append(rid)
    return {
        "answer_run_id": answer.run["run_id"],
        "rule": 'answered records where sha256(answer_run_id + ":" + id) mod 100 < 20 '
        "(SCORING §6), plus abstention disagreements and judge errors",
        "sample": sample,
        "answer_run_sample": [i for i in answer.spot_ids if i in set(selection)],
        "targeted_h1": [i for i in TARGETED_H1 if i in set(selection)],
        "abstention_disagreements": disagreements,
        "judge_errors": errors,
    }


def write_judge_summary(run_dir: Path, run: dict, ctx: Context, out_root: Path) -> str:
    rows, raw, _ = load_results(run_dir / JUDGMENTS)
    lines = parse_lines(raw)
    spot = json.loads((run_dir / SPOT_CHECK).read_text(encoding="utf-8"))
    original = None
    if run.get("repeat_of"):
        _, o_raw, _ = load_results(out_root / run["repeat_of"] / JUDGMENTS)
        original = parse_lines(o_raw)
    pilot = None
    pilot_dir = out_root / PILOT_ANSWER_RUN
    if (pilot_dir / "results.jsonl").exists():
        pilot, _, _ = load_results(pilot_dir / "results.jsonl")
    summary = build_summary(
        run,
        lines,
        ctx.answer.rows,
        ctx.records,
        out_root,
        spot=spot,
        answer_spot_ids=ctx.answer.spot_ids,
        original_lines=original,
        pilot_rows=pilot,
    )
    write_json(run_dir / SUMMARY_JSON, summary, ctx.secrets)
    text = safe_text(render(summary), ctx.secrets, SUMMARY_MD)
    (run_dir / SUMMARY_MD).write_text(text, encoding="utf-8", newline="\n")
    return text


def execute(
    run_dir: Path,
    run: dict,
    ctx: Context,
    llm_inner: object,
    limits: Limits,
    stop_after_errors: int,
    backends: JudgeBackends,
    out_root: Path,
    stop_after_judge_errors: int = DEFAULT_STOP_AFTER_JUDGE_ERRORS,
) -> int:
    judgments = run_dir / JUDGMENTS
    selection = run["fingerprint"]["selection"]
    rows, before, _ = load_results(judgments)
    todo = [i for i in selection if i not in rows or rows[i]["status"] == "error"]
    stops = {
        "judge_errors": stop_after_judge_errors,
        "judge_error_ids": [i for i in selection if i in rows and has_judge_error(rows[i])],
    }
    run.update(status="running", status_reason=None, updated_at=_now(), provider_try_again_at=None)
    segment = start_segment(run)
    write_run(run_dir, run, ctx.secrets)
    exit_code, reason, stop_lines, meter = 0, None, [], {}
    try:
        exit_code, reason, stop_lines = run_records(
            todo, ctx, llm_inner, limits, stop_after_errors, backends, run, run_dir, meter, stops
        )
    except KeyboardInterrupt:
        exit_code, reason = 130, "interrupted"
    except Exception as exc:
        exit_code, reason = 1, f"error: {type(exc).__name__}"
        raise
    finally:
        rows, after, _ = load_results(judgments)
        done = sum(1 for i in selection if i in rows and rows[i]["status"] != "error")
        if reason is None and done < len(selection):
            exit_code, reason = EXIT_STOPPED, "provider errors: --resume re-runs those records"
        complete = done == len(selection) and reason is None
        run.update(
            status="complete" if complete else "partial",
            status_reason=None if complete else reason,
            updated_at=_now(),
            counts={
                "selected": len(selection),
                "completed": done,
                "errors": sum(1 for i in selection if (rows.get(i) or {}).get("status") == "error"),
            },
        )
        end_segment(segment, run, len(after) - len(before), meter)
        write_run(run_dir, run, ctx.secrets)
        previous = json.loads((run_dir / SPOT_CHECK).read_text(encoding="utf-8"))
        write_json(
            run_dir / SPOT_CHECK, spot_check_data(run, ctx.answer, rows, previous), ctx.secrets
        )
        text = write_judge_summary(run_dir, run, ctx, out_root)
        write_run(run_dir, run, ctx.secrets)
    print(text)
    if not complete:
        for line in stop_lines or [f"Stopped: {reason}"]:
            say(line)
        say(f"Resume with: uv run python -m eval.run_judge --resume {run['run_id']}")
    say(f"Run folder: {run_dir}")
    return exit_code


# ---------------------------------------------------------------- schema check


SCHEMA_CHECK_CHUNK = {
    "chunk_id": "0000000000000001",
    "scheme_id": "pmay_u",
    "document_title": "Test document for the schema check",
    "section": "Test section",
    "page_start": 3,
    "page_end": 3,
    "text": "Test Scheme Alpha gives each member a blue card. The card is valid for two years.",
}
SCHEMA_CHECK_RECORD = SimpleNamespace(
    id="d000",
    question="What does Test Scheme Alpha give its members?",
    expected_behaviour="answer",
    expected_schemes=["pmay_u"],
    expected_key_facts=["Each member gets a blue card"],
    must_not_contain=["a red card"],
)
SCHEMA_CHECK_ANSWER = {
    "sentences": [
        {
            "text": "PMAY-U: Test Scheme Alpha gives each member a blue card.",
            "scheme_id": "pmay_u",
            "citation_numbers": [1],
            "chunk_ids": [SCHEMA_CHECK_CHUNK["chunk_id"]],
        }
    ],
    "notices": [],
}
RATE_LIMIT_KEYS = ("limit_tokens", "remaining_tokens", "reset_tokens", "remaining_requests")


def schema_check(settings: Settings, backends: JudgeBackends, out_root: Path) -> int:
    """Two requests (one per call type) on a fictional record and passage; exit 0 only if
    every check passes. Writes out_root/judge_schema_check/<ts>.json."""
    js = judge_settings(settings)
    secrets = settings.secret_values()
    backends.logging(js)
    try:
        inner = backends.llm(js)
    except LLMError as exc:
        info = sanitize_provider_error(str(exc), max_retries=js.llm_max_retries)
        raise RunError(f"cannot create the LLM provider: {describe_error(info)}") from None
    pacer = Pacer(
        Limits(output_tokens=js.llm_max_completion_tokens),
        clock=backends.clock,
        sleep=backends.sleep,
    )
    llm = PacedLLM(inner, pacer, max_retries=js.llm_max_retries, keep_error_code=True)
    view = build_view(
        SCHEMA_CHECK_RECORD, SCHEMA_CHECK_ANSWER, applicable_fields("answer", False, 1)
    )
    load = chunk_loader({SCHEMA_CHECK_CHUNK["chunk_id"]: SCHEMA_CHECK_CHUNK})
    calls = {
        "behaviour": (
            behaviour_messages(view, load_prompt("behaviour")),
            BehaviourJudgment,
            lambda out: check_behaviour(
                out,
                question_id=view.question_id,
                key_facts=1,
                must_not_contain=1,
                sentence_texts=[s.text for s in view.sentences],
                applicable=view.applicable,
            ),
        ),
        "citation": (
            citation_messages(view, 0, load, load_prompt("citation")),
            CitationJudgment,
            lambda out: check_citation(
                out,
                question_id=view.question_id,
                sentence_index=0,
                chunk_ids=[SCHEMA_CHECK_CHUNK["chunk_id"]],
            ),
        ),
    }
    report: dict = {
        "model": js.groq_model,
        "max_completion_tokens": js.llm_max_completion_tokens,
        "calls": {},
    }
    ok = True
    try:
        for call, (messages, model, check) in calls.items():
            name = BEHAVIOUR_SCHEMA_NAME if call == "behaviour" else CITATION_SCHEMA_NAME
            entry: dict = {"checks": {}}
            try:
                response = llm.complete_json(messages, SCHEMAS[call], name)
            except LLMError:
                entry["checks"]["http_200"] = False
                entry["error"] = llm.usage()["calls"][-1]["error"]
                report["calls"][call] = entry
                ok = False
                continue
            out, problems = parse(response.content, model)
            if out is not None:
                problems = check(out)
            headers = response.rate_limits[-1] if response.rate_limits else {}
            entry["checks"] = {
                "http_200": True,
                "finish_reason_stop": response.finish_reason == "stop",
                "valid_output": out is not None and not problems,
                "token_usage": response.prompt_tokens > 0 and response.completion_tokens > 0,
                "rate_limit_headers": all(
                    headers.get(k, "unavailable") != "unavailable" for k in RATE_LIMIT_KEYS
                ),
            }
            entry |= {
                "problems": [p.message for p in problems],
                "output": out.model_dump(mode="json") if out is not None else None,
                "finish_reason": response.finish_reason,
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "rate_limits": {k: headers.get(k, "unavailable") for k in RATE_LIMIT_KEYS},
            }
            ok = ok and all(entry["checks"].values())
            report["calls"][call] = entry
    finally:
        close = getattr(inner, "close", None)
        if close is not None:
            close()
    report["passed"] = ok
    folder = out_root / SCHEMA_CHECK_DIR
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
    write_json(path, report, secrets)
    say(f"Schema check {'passed' if ok else 'FAILED'}: {path}")
    return 0 if ok else 1


# ---------------------------------------------------------------- command line


def main(argv: list[str] | None = None, *, backends: JudgeBackends | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--file", type=Path, help="dev dataset (default eval/dev.jsonl)")
    parser.add_argument("--out", type=Path, help="parent folder of the runs (default eval/reports)")
    parser.add_argument("--answer-run", metavar="RUN_ID", help="answer run to judge (new runs)")
    parser.add_argument("--ids", help="comma-separated record ids (new runs and repeats)")
    pacing = parser.add_argument_group("pacing (each invocation)")
    pacing.add_argument("--tpm", type=int, help=f"tokens per minute (default {DEFAULT_TPM})")
    pacing.add_argument("--rpd", type=int, help=f"requests per day (default {DEFAULT_RPD})")
    pacing.add_argument("--max-requests", type=int, help="stop before exceeding N requests")
    pacing.add_argument(
        "--stop-after-errors", type=int, help="stop after N provider errors in a row"
    )
    pacing.add_argument(
        "--stop-after-judge-errors",
        type=int,
        help=f"stop once N records have a judge_error (default {DEFAULT_STOP_AFTER_JUDGE_ERRORS})",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--resume", metavar="JUDGE_RUN_ID")
    action.add_argument("--summarize", metavar="JUDGE_RUN_ID")
    action.add_argument("--repeat-of", metavar="JUDGE_RUN_ID")
    action.add_argument("--schema-check", action="store_true")
    args = parser.parse_args(argv)

    for value in (args.resume, args.summarize, args.repeat_of, args.answer_run):
        if value and not RUN_ID.fullmatch(value):
            parser.error(f"not a run id: {value!r}")
        if value and RUN_ID.fullmatch(value).group(1) != "dev":
            parser.error("the judge runs on dev runs only")
    if (args.resume or args.summarize or args.schema_check) and (args.ids or args.answer_run):
        parser.error("--ids and --answer-run apply to new runs and repeats only")
    if args.repeat_of and (args.answer_run or not args.ids):
        parser.error("--repeat-of needs --ids and takes the answer run from the original")
    if not (
        args.resume or args.summarize or args.repeat_of or args.schema_check or args.answer_run
    ):
        parser.error("give --answer-run, --resume, --summarize, --repeat-of or --schema-check")
    limits = [
        args.tpm,
        args.rpd,
        args.max_requests,
        args.stop_after_errors,
        args.stop_after_judge_errors,
    ]
    if any(v is not None and v < 1 for v in limits):
        parser.error("pacing limits must be at least 1")
    try:
        dataset_path = authorize_split("dev", args.file)
    except ValueError as exc:
        parser.error(str(exc))
    out_root = Path(os.path.realpath(args.out)) if args.out else REPORTS_DIR
    backends = backends or JudgeBackends()
    MASKS.start()
    settings = get_settings()
    try:
        if args.schema_check:
            return schema_check(settings, backends, out_root)
        return run_or_resume(args, settings, dataset_path, out_root, backends)
    except RunError as exc:
        say(f"Error: {exc}")
        return 1


def _load_judge_run(out_root: Path, run_id: str) -> tuple[Path, dict]:
    run_dir = out_root / run_id
    path = run_dir / RUN_FILE
    if not path.is_file():
        raise RunError(f"no judge run at {run_dir}")
    run = json.loads(path.read_text(encoding="utf-8"))
    if run.get("mode") not in (MODE_JUDGE, MODE_REPEAT):
        raise RunError(f"{run_id} is not a judge run")
    return run_dir, run


def _select(answer: AnswerRun, ids: str | None, within: list[str] | None = None) -> list[str]:
    order = list(answer.run["fingerprint"]["selection"])
    allowed = within if within is not None else order
    if not ids:
        return [i for i in order if i in set(allowed)]
    wanted = [i.strip() for i in ids.split(",") if i.strip()]
    unknown = [i for i in wanted if i not in set(allowed)]
    if unknown:
        raise RunError(f"record id(s) not in the run: {', '.join(unknown)}")
    return [i for i in order if i in set(wanted)]


def _shown(path: Path) -> str:
    path = path.resolve()
    return (
        path.relative_to(PROJECT_ROOT).as_posix()
        if path.is_relative_to(PROJECT_ROOT)
        else str(path)
    )


def run_or_resume(
    args: argparse.Namespace,
    settings: Settings,
    dataset_path: Path,
    out_root: Path,
    backends: JudgeBackends,
) -> int:
    js = judge_settings(settings)
    secrets = settings.secret_values()
    existing = args.resume or args.summarize
    if existing:
        run_dir, run = _load_judge_run(out_root, existing)
        answer_id = run["fingerprint"]["answer_run"]["run_id"]
    else:
        original = _load_judge_run(out_root, args.repeat_of)[1] if args.repeat_of else None
        answer_id = original["fingerprint"]["answer_run"]["run_id"] if original else args.answer_run
    answer = load_answer_run(out_root, answer_id)
    records = load_dataset(dataset_path, answer.run["fingerprint"]["dataset_sha256"])
    if args.summarize and answer.files != run["fingerprint"]["answer_run"]["files"]:
        raise RunError("the answer run's files differ from the ones this judge run used")
    if args.summarize:
        ctx = Context(js, records, answer, chunk_loader({}), {}, secrets)
        print(write_judge_summary(run_dir, run, ctx, out_root))
        return 0
    load = load_chunks(settings, answer.run)
    prompts = {call: load_prompt(call) for call in CALL_TYPES}
    ctx = Context(js, records, answer, load, prompts, secrets)

    if existing:  # resume
        current = judge_fingerprint(
            js,
            pass_type=run["fingerprint"]["pass_type"],
            selection=run["fingerprint"]["selection"],
            answer_run=answer.run,
            answer_files=answer.files,
        )
        changed = fingerprint_diff(run["fingerprint"], current)
        if changed:
            raise RunError("cannot resume, changed since the run started: " + ", ".join(changed))
        MASKS.start(run.get("redaction"))
        rows, raw, partial = load_results(run_dir / JUDGMENTS)
        if partial:
            tmp = run_dir / (JUDGMENTS + ".tmp")
            tmp.write_bytes(b"".join(line + b"\n" for line in raw))
            replace_file(tmp, run_dir / JUDGMENTS)
            run.setdefault("repairs", []).append(
                {"at": _now(), "dropped_incomplete_line_bytes": partial}
            )
    else:
        if original is not None:
            selection = _select(answer, args.ids, original["fingerprint"]["selection"])
            fp = judge_fingerprint(
                js,
                pass_type=PASS_REPEAT,
                selection=selection,
                answer_run=answer.run,
                answer_files=answer.files,
            )
            changed = fingerprint_diff(comparable(original["fingerprint"]), comparable(fp))
            if changed:
                raise RunError(
                    "cannot repeat, changed since the original run: " + ", ".join(changed)
                )
            mode = MODE_REPEAT
        else:
            selection = _select(answer, args.ids)
            fp = judge_fingerprint(
                js,
                pass_type=PASS_FULL,
                selection=selection,
                answer_run=answer.run,
                answer_files=answer.files,
            )
            mode = MODE_JUDGE
        # the provider first, so a missing key fails before anything is written
        inner = _provider(js, backends)
        try:
            run_id, run_dir = new_run_dir(out_root, "dev", mode)
            run = {
                "run_id": run_id,
                "mode": mode,
                "split": "dev",
                "status": "running",
                "status_reason": None,
                "created_at": _now(),
                "updated_at": _now(),
                "commit": _git_commit(),
                "repeat_of": args.repeat_of,
                "dataset": {"file": _shown(dataset_path), "sha256": fp["dataset_sha256"]},
                "fingerprint": fp,
                "fingerprint_sha256": _sha256_bytes(json.dumps(fp, sort_keys=True).encode()),
                "counts": {"selected": len(selection), "completed": 0},
                "repairs": [],
            }
            run["pacing"] = _pacing(args, js)
            write_run(run_dir, run, secrets)
            write_json(run_dir / SPOT_CHECK, spot_check_data(run, answer, {}, None), secrets)
            return execute(
                run_dir,
                run,
                ctx,
                inner,
                _limits(args, js),
                _stop(args),
                backends,
                out_root,
                _judge_stop(args),
            )
        finally:
            _close(inner)
    inner = _provider(js, backends)
    try:
        run["pacing"] = _pacing(args, js)
        return execute(
            run_dir,
            run,
            ctx,
            inner,
            _limits(args, js),
            _stop(args),
            backends,
            out_root,
            _judge_stop(args),
        )
    finally:
        _close(inner)


def _provider(js: Settings, backends: JudgeBackends) -> object:
    backends.logging(js)
    try:
        return backends.llm(js)
    except LLMError as exc:
        info = sanitize_provider_error(str(exc), max_retries=js.llm_max_retries)
        raise RunError(f"cannot create the LLM provider: {describe_error(info)}") from None


def _limits(args: argparse.Namespace, js: Settings) -> Limits:
    return Limits(
        tpm=args.tpm or DEFAULT_TPM,
        rpd=args.rpd or DEFAULT_RPD,
        max_requests=args.max_requests,
        output_tokens=js.llm_max_completion_tokens,
    )


def _stop(args: argparse.Namespace) -> int:
    return args.stop_after_errors or DEFAULT_STOP_AFTER_ERRORS


def _judge_stop(args: argparse.Namespace) -> int:
    return args.stop_after_judge_errors or DEFAULT_STOP_AFTER_JUDGE_ERRORS


def _pacing(args: argparse.Namespace, js: Settings) -> dict:
    return _limits(args, js).as_dict() | {
        "stop_after_errors": _stop(args),
        "stop_after_judge_errors": _judge_stop(args),
    }


def _close(llm: object) -> None:
    close = getattr(llm, "close", None)
    if close is not None:
        close()


if __name__ == "__main__":
    raise SystemExit(main())
