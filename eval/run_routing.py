"""Measure the chat router on the dev routing set. Calls Groq (one call per message).

    uv run python -m eval.run_routing                        # new run in eval/reports/
    uv run python -m eval.run_routing --resume <RUN_ID>      # finish a stopped run
    uv run python -m eval.run_routing --summarize <RUN_ID>   # rebuild the summary, no calls

Dev only: the set is the fixed file eval/routing_dev.jsonl (the dev questions with route
labels, plus hand-written messages) and there is no option to read another file, so the
held-out test split cannot be used here.

Each message has one expected label; where a message could fairly go two ways, `also_ok`
lists the other acceptable label. The summary reports exact and acceptable agreement, the
confusion table, and the error that matters most: a message about the three schemes
labelled out of scope (the chat would refuse it).

Calls are paced to Groq's limits (eval.pacing); a daily limit stops the run cleanly and
--resume continues it. Provider error text is never kept, only its sanitized summary.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from app.agent.router import LLMRouter, Route, RouterError

EVAL_DIR = Path(__file__).resolve().parent
ROUTING_SET = EVAL_DIR / "routing_dev.jsonl"
DEV_SET = EVAL_DIR / "dev.jsonl"
REPORTS = EVAL_DIR / "reports"
LABELS = [r.value for r in Route]
Label = Literal["info", "eligibility", "out_of_scope"]


class RoutingCase(BaseModel):
    id: str = Field(pattern=r"^(d|r)[0-9]{3}$", description="d### (a dev question) or r###")
    message: str = Field(min_length=1)
    expected: Label
    also_ok: list[Label] = []
    language: Literal["en", "hi", "hi-Latn", "hinglish"]
    note: str = ""

    def accepts(self, label: str) -> bool:
        return label == self.expected or label in self.also_ok


def load_cases(path: Path = ROUTING_SET, dev: Path = DEV_SET) -> list[RoutingCase]:
    """The routing set, checked: unique ids, and every d### is the dev question verbatim."""
    cases = [RoutingCase.model_validate_json(x) for x in path.read_text("utf-8").splitlines() if x]
    ids = [c.id for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate ids in the routing set")
    questions = {}
    for line in dev.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            questions[record["id"]] = record["question"]
    for c in cases:
        if c.id.startswith("d") and questions.get(c.id) != c.message:
            raise ValueError(f"{c.id}: not the dev question")
        if c.expected in c.also_ok:
            raise ValueError(f"{c.id}: also_ok repeats the expected label")
    return cases


# ---------------------------------------------------------------- running


def classify_row(case: RoutingCase, router: LLMRouter) -> dict:
    row = {"id": case.id, "expected": case.expected, "also_ok": case.also_ok, "got": "error"}
    try:
        route, response = router.classify(case.message)
    except RouterError as exc:
        row["error"] = str(exc)
        return row
    row.update(
        got=route.value,
        latency_s=round(response.latency_s, 3),
        prompt_tokens=response.prompt_tokens,
        completion_tokens=response.completion_tokens,
        reasoning_tokens=response.reasoning_tokens,
        finish_reason=response.finish_reason,
    )
    return row


def run_cases(
    cases: Iterable[RoutingCase],
    router: LLMRouter,
    results: Path,
    *,
    stop: Callable[[], str | None] = lambda: None,
) -> str | None:
    """Classify the cases not yet in `results`, appending one line each. Returns why it
    stopped early (None: all done)."""
    done = (
        {json.loads(x)["id"] for x in results.read_text("utf-8").splitlines() if x}
        if results.exists()
        else set()
    )
    for case in cases:
        if case.id in done:
            continue
        if reason := stop():
            return reason
        row = classify_row(case, router)
        reason = stop()
        if reason and row["got"] == "error":
            return reason  # failed on the limit: not recorded, so --resume tries it again
        with results.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if reason:
            return reason
    return None


# ---------------------------------------------------------------- summary


def summarize(cases: list[RoutingCase], rows: list[dict], run: dict) -> str:
    by_id = {c.id: c for c in cases}
    rows = [r for r in rows if r["id"] in by_id]
    n = len(rows)
    exact = sum(r["got"] == r["expected"] for r in rows)
    ok = sum(by_id[r["id"]].accepts(r["got"]) for r in rows)
    # about the three schemes, labelled out of scope where that is not acceptable
    refused = [
        r for r in rows if r["got"] == "out_of_scope" and not by_id[r["id"]].accepts(r["got"])
    ]
    errors = [r for r in rows if r["got"] == "error"]

    def pct(k: int, d: int) -> str:
        return f"{k}/{d} ({100 * k / d:.1f}%)" if d else "0/0"

    out = [
        f"# Routing run {run['run_id']}",
        "",
        f"Model {run['model']} · reasoning {run['reasoning_effort']} · prompt {run['prompt_version']}"
        f" · routing set sha256 {run['routing_set_sha256'][:12]} · commit {run['commit']}",
        f"Messages classified: {n} of {len(cases)}",
        "",
        f"- Exact label: {pct(exact, n)}",
        f"- Acceptable label (expected or also_ok): {pct(ok, n)}",
        f"- About the three schemes but labelled out of scope (would be refused): {len(refused)}",
        f"- Errors (no label): {len(errors)}",
        "",
        "## Expected (rows) by label given (columns)",
        "",
        "| expected | " + " | ".join(LABELS) + " | error |",
        "|---|" + "---:|" * (len(LABELS) + 1),
    ]
    table = Counter((r["expected"], r["got"]) for r in rows)
    for e in LABELS:
        out.append(f"| {e} | " + " | ".join(str(table[e, g]) for g in [*LABELS, "error"]) + " |")
    out += ["", "## By language (romanised Hindi and Hinglish: few messages, directional)", ""]
    out += ["| language | n | exact | acceptable |", "|---|---:|---:|---:|"]
    for lang in ("en", "hi", "hi-Latn", "hinglish"):
        sub = [r for r in rows if by_id[r["id"]].language == lang]
        if sub:
            e = sum(r["got"] == r["expected"] for r in sub)
            a = sum(by_id[r["id"]].accepts(r["got"]) for r in sub)
            out.append(f"| {lang} | {len(sub)} | {e} | {a} |")
    misses = [r for r in rows if r["got"] != r["expected"]]
    out += ["", f"## Not the expected label ({len(misses)})", ""]
    for r in misses:
        c = by_id[r["id"]]
        mark = "acceptable" if c.accepts(r["got"]) else "WRONG"
        also = f" (also ok: {', '.join(c.also_ok)})" if c.also_ok else ""
        out.append(
            f"- {r['id']} {mark}: expected {r['expected']}{also}, got {r['got']}: {c.message}"
        )
        if r.get("error"):
            out.append(f"  - error: {r['error']}")
    timed = [r for r in rows if "latency_s" in r]
    if timed:
        lat = sorted(r["latency_s"] for r in timed)
        out += [
            "",
            "## Cost",
            "",
            f"- Latency: median {lat[len(lat) // 2]:.2f} s, max {lat[-1]:.2f} s",
            f"- Tokens: {sum(r['prompt_tokens'] for r in timed)} in, "
            f"{sum(r['completion_tokens'] for r in timed)} out "
            f"(reasoning {sum(r['reasoning_tokens'] for r in timed)})",
        ]
    return "\n".join(out) + "\n"


def read_rows(results: Path) -> list[dict]:
    return [json.loads(x) for x in results.read_text(encoding="utf-8").splitlines() if x]


# ---------------------------------------------------------------- command line


def _commit() -> str:
    head = EVAL_DIR.parent / ".git" / "HEAD"
    try:
        ref = head.read_text(encoding="utf-8").strip()
        if ref.startswith("ref: "):
            return (EVAL_DIR.parent / ".git" / ref[5:]).read_text(encoding="utf-8").strip()[:12]
        return ref[:12]
    except OSError:
        return "unknown"


def main(argv: list[str] | None = None, *, make_router: Callable | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure the chat router on the dev routing set.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", metavar="RUN_ID", help="finish a stopped run")
    group.add_argument("--summarize", metavar="RUN_ID", help="rebuild a run's summary, no calls")
    parser.add_argument("--out", type=Path, default=REPORTS, help="reports folder")
    parser.add_argument("--tpm", type=int, default=8000, help="tokens per minute")
    parser.add_argument("--rpd", type=int, default=1000, help="requests per day")
    parser.add_argument("--max-requests", type=int, help="stop before exceeding N requests")
    args = parser.parse_args(argv)

    cases = load_cases()
    run_id = args.resume or args.summarize
    if run_id is None:
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "_dev_routing"
    run_dir = args.out / run_id
    run_file, results = run_dir / "run.json", run_dir / "results.jsonl"
    if (args.resume or args.summarize) and not run_file.exists():
        print(f"no such run: {run_dir}", file=sys.stderr)
        return 1

    stopped = None
    if not args.summarize:
        router, stop, run = (make_router or _live_router)(args)
        if args.resume:
            run = json.loads(run_file.read_text(encoding="utf-8"))
            if run["routing_set_sha256"] != _sha(ROUTING_SET):
                print("the routing set changed since this run started", file=sys.stderr)
                return 1
        else:
            run_dir.mkdir(parents=True)
            run = {
                **run,
                "run_id": run_id,
                "routing_set_sha256": _sha(ROUTING_SET),
                "commit": _commit(),
            }
            run_file.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        stopped = run_cases(cases, router, results, stop=stop)
    run = json.loads(run_file.read_text(encoding="utf-8"))
    rows = read_rows(results) if results.exists() else []
    summary = summarize(cases, rows, run)
    (run_dir / "summary.md").write_text(summary, encoding="utf-8", newline="\n")
    print(summary)
    if stopped:
        print(f"Stopped: {stopped}. Continue with --resume {run_id}", file=sys.stderr)
        return 2
    return 0


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _live_router(args: argparse.Namespace) -> tuple[LLMRouter, Callable[[], str | None], dict]:
    """The real router behind the pacer: per-minute limits are waited out; a daily limit or
    --max-requests stops the run."""
    from app.agent.router import router_settings
    from app.config import get_settings
    from app.llm.provider import GroqProvider
    from eval.pacing import Limits, PacedLLM, Pacer, describe_error, retry_allowed

    settings = router_settings(get_settings())
    pacer = Pacer(
        Limits(
            tpm=args.tpm,
            rpd=args.rpd,
            max_requests=args.max_requests,
            output_tokens=settings.llm_max_completion_tokens,
        )
    )
    llm = PacedLLM(
        GroqProvider(settings, should_retry=retry_allowed),
        pacer,
        max_retries=settings.llm_max_retries,
    )

    def stop() -> str | None:
        if llm.daily_limited:
            return describe_error(llm.daily_limited)
        return pacer.budget_stop(need=settings.llm_max_retries + 1)

    run = {
        "model": settings.groq_model,
        "reasoning_effort": settings.llm_reasoning_effort,
        "max_completion_tokens": settings.llm_max_completion_tokens,
        "prompt_version": settings.router_prompt_version,
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    return LLMRouter(llm, settings.router_prompt_version), stop, run


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    sys.exit(main())
