"""Blind human spot-check of a judge run (eval/SCORING.md §6 with its 2026-11-09 amendment).

    uv run python scripts/judge_spot_check.py <JUDGE_RUN_ID> --labeller NAME
    uv run python scripts/judge_spot_check.py <JUDGE_RUN_ID> --labeller NAME --targeted
    uv run python scripts/judge_spot_check.py <JUDGE_RUN_ID> --agreement
    uv run python scripts/judge_spot_check.py --discarded --answer-run <ANSWER_RUN_ID> --labeller NAME

Labelling shows exactly what the judge saw: the messages in the judge run's inputs.jsonl,
checked against their recorded sha256 and against messages rebuilt from the answer run
and the dataset. It never opens judgments.jsonl or the summaries, and it does not say why
a record was sampled. You give the same labels the judge gives (key facts and the
sentences stating them, must_not_contain, sentence types, the optional fields that
apply, sentence and per-citation support); each answer passes the judge's own checks.

- default: the §6 sample (keyed on the answer run id) plus any judge errors, written to
  eval/reports/human_labels/<JUDGE_RUN_ID>.jsonl;
- --targeted: the 6 answer_with_staleness records, d003 and d005, written to
  <JUDGE_RUN_ID>_targeted_h1.jsonl (outside the status); a record already labelled in the
  §6 file is not asked again;
- --agreement: once every §6 record is labelled, locks both label files (their hashes
  are recorded; later edits make the labels unusable) and rebuilds the judge summary,
  which then compares them with the judge;
- --discarded: a human reading of the model output the pipeline discarded for d016 and
  d098 (H2b) and d058 and d086 (H6), from the answer run (read-only). Written to
  eval/reports/human_labels/discarded_review.jsonl. Never shown to the judge and never a
  metric.
Labelling resumes where it stopped: records already labelled are skipped.
"""

import argparse
import json
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.dataset import authorize_split  # noqa: E402
from eval.human_labels import (  # noqa: E402
    DISCARDED_REVIEW,
    append_label,
    labels_dir,
    labels_path,
    load_labels,
    lock_path,
    write_lock,
)
from eval.hypotheses import DISCARDED_FINDINGS, DISCARDED_REVIEW_IDS  # noqa: E402
from eval.judge_input import (  # noqa: E402
    behaviour_messages,
    build_view,
    cited_sentences,
    load_prompt,
    messages_sha256,
)
from eval.judge_schema import (  # noqa: E402
    OPTIONAL_FIELDS,
    BehaviourJudgment,
    CitationJudgment,
    check_behaviour,
    check_citation,
)
from eval.run_eval import REPORTS_DIR, RUN_ID  # noqa: E402
from eval.run_judge import (  # noqa: E402
    INPUTS,
    SPOT_CHECK,
    applicable_for,
    load_answer_run,
    load_dataset,
)

KEY_FACT_KEYS = {"p": "present", "pa": "partial", "m": "missing", "c": "contradicted"}
SUPPORT_KEYS = {"f": "full", "p": "partial", "n": "none"}
SENTENCE_TYPE_KEYS = {"f": "scheme_fact", "c": "not_covered", "r": "referral_or_question"}

Ask = Callable[[str], str]
Show = Callable[[str], None]


class SpotCheckError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# ---------------------------------------------------------------- reading (blind)


def load_inputs(run_dir: Path) -> dict[tuple, dict]:
    """(id, call, sentence_index) -> the latest input line, its sha256 verified."""
    out = {}
    for line in (run_dir / INPUTS).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if messages_sha256(entry["messages"]) != entry["sha256"]:
            raise SpotCheckError(f"inputs.jsonl: {entry['id']} {entry['call']} fails its sha256")
        out[(entry["id"], entry["call"], entry["sentence_index"])] = entry
    return out


def sample_ids(run_dir: Path, targeted: bool) -> list[str]:
    """Ids to label, without the reason each was sampled."""
    spot = json.loads((run_dir / SPOT_CHECK).read_text(encoding="utf-8"))
    if targeted:
        return list(spot["targeted_h1"])
    return sorted(set(spot["sample"]) | set(spot["judge_errors"]))


# ---------------------------------------------------------------- asking


def _choice(ask: Ask, prompt: str, keys: dict[str, str]) -> str:
    options = "/".join(keys)
    while True:
        answer = ask(f"{prompt} [{options}]: ").strip().lower()
        if answer in keys:
            return keys[answer]


def _yes_no(ask: Ask, prompt: str) -> bool:
    return _choice(ask, prompt, {"y": "yes", "n": "no"}) == "yes"


def _indices(ask: Ask, prompt: str, n: int) -> list[int]:
    while True:
        raw = ask(f"{prompt} (comma-separated, 0-{n - 1}): ").replace(" ", "")
        try:
            values = [int(x) for x in raw.split(",") if x]
        except ValueError:
            continue
        if values and len(set(values)) == len(values) and all(0 <= v < n for v in values):
            return values


def label_behaviour(view: object, ask: Ask, show: Show) -> dict:
    """The behaviour labels, re-asked until they pass the judge's own checks."""
    texts = [s.text for s in view.sentences]
    while True:
        key_facts = []
        for i, fact in enumerate(view.key_facts):
            show(f"Key fact [{i}]: {fact}")
            label = _choice(
                ask, "  label (present / partial / missing / contradicted)", KEY_FACT_KEYS
            )
            sentences = (
                [] if label == "missing" else _indices(ask, "  stated in sentences", len(texts))
            )
            key_facts.append({"index": i, "label": label, "sentences": sentences})
        violations = []
        for i, item in enumerate(view.must_not_contain):
            show(f"Must not contain [{i}]: {item}")
            violated = _yes_no(ask, "  violated?")
            evidence = ask("  exact quote from the answer: ") if violated else ""
            violations.append({"index": i, "violated": violated, "evidence": evidence})
        claims = [
            {
                "index": s.index,
                "sentence_type": _choice(
                    ask,
                    f"Sentence [{s.index}] type (f = scheme_fact, c = not_covered, "
                    "r = referral_or_question)",
                    SENTENCE_TYPE_KEYS,
                ),
            }
            for s in view.sentences
        ]
        out = {
            "question_id": view.question_id,
            "key_facts": key_facts,
            "must_not_contain_violations": violations,
            "sentences": claims,
            **{
                f: (_yes_no(ask, f"{f}?") if f in view.applicable else None)
                for f in OPTIONAL_FIELDS
            },
            "abstention_classification": (
                _choice(
                    ask, "abstention_classification", {"a": "abstention", "n": "non_abstention"}
                )
                if "abstention_classification" in view.applicable
                else "not_applicable"
            ),
            "reason": "",
        }
        problems = check_behaviour(
            BehaviourJudgment.model_validate(out),
            question_id=view.question_id,
            key_facts=len(view.key_facts),
            must_not_contain=len(view.must_not_contain),
            sentence_texts=texts,
            applicable=view.applicable,
        )
        if not problems:
            return out
        show("Not accepted: " + "; ".join(p.message for p in problems) + ". Please label again.")


def label_citation(view: object, sentence: object, ask: Ask, show: Show) -> dict:
    while True:
        citations = [
            {
                "chunk_id": c,
                "support": _choice(
                    ask, f"  passage {c} on its own supports the sentence", SUPPORT_KEYS
                ),
            }
            for c in sentence.chunk_ids
        ]
        support = _choice(ask, "  all cited passages together support the sentence", SUPPORT_KEYS)
        out = {
            "question_id": view.question_id,
            "sentence_index": sentence.index,
            "support": support,
            "citations": citations,
        }
        problems = check_citation(
            CitationJudgment.model_validate(out),
            question_id=view.question_id,
            sentence_index=sentence.index,
            chunk_ids=list(sentence.chunk_ids),
        )
        if not problems:
            return out
        show("Not accepted: " + "; ".join(p.message for p in problems) + ". Please label again.")


def label_run(
    judge_run_id: str,
    reports_root: Path,
    dataset_path: Path,
    labeller: str,
    *,
    targeted: bool = False,
    ask: Ask = input,
    show: Show = print,
) -> int:
    run_dir = reports_root / judge_run_id
    if lock_path(reports_root, judge_run_id).exists():
        raise SpotCheckError("the labels are locked (--agreement ran); they cannot change")
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    answer = load_answer_run(reports_root, run["fingerprint"]["answer_run"]["run_id"])
    if answer.files != run["fingerprint"]["answer_run"]["files"]:
        raise SpotCheckError("the answer run's files differ from the ones the judge used")
    records = load_dataset(dataset_path, run["fingerprint"]["dataset_sha256"])
    inputs = load_inputs(run_dir)
    out_path = labels_path(reports_root, judge_run_id, targeted=targeted)
    done = set(load_labels(out_path))
    if targeted:  # labelled once: a record in the §6 file is reused there
        done |= set(load_labels(labels_path(reports_root, judge_run_id)))
    behaviour_prompt = load_prompt("behaviour")
    for rid in sample_ids(run_dir, targeted):
        row = answer.rows[rid]
        if rid in done or row["status"] != "answered":
            continue
        view = build_view(records[rid], row["answer"], applicable_for(row))
        shown = inputs.get((rid, "behaviour", None))
        if shown is None or shown["sha256"] != messages_sha256(
            behaviour_messages(view, behaviour_prompt)
        ):
            raise SpotCheckError(f"{rid}: the recorded judge input does not match the answer run")
        show("=" * 78)
        show(shown["messages"][1]["content"])
        behaviour = label_behaviour(view, ask, show)
        citations, hashes = {}, {}
        for sentence in cited_sentences(view):
            entry = inputs.get((rid, "citation", sentence.index))
            if entry is None:
                raise SpotCheckError(
                    f"{rid}: no recorded citation input for sentence {sentence.index}"
                )
            show("-" * 78)
            show(entry["messages"][1]["content"])
            citations[str(sentence.index)] = label_citation(view, sentence, ask, show)
            hashes[str(sentence.index)] = entry["sha256"]
        append_label(
            out_path,
            {
                "id": rid,
                "labeller": labeller,
                "labelled_at": _now(),
                "input_sha256": {"behaviour": shown["sha256"], "citation": hashes},
                "behaviour": behaviour,
                "citations": citations,
                "note": ask("Note (optional): ").strip(),
            },
        )
    return 0


# ---------------------------------------------------------------- agreement


def agreement(judge_run_id: str, reports_root: Path, dataset_path: Path) -> int:
    run_dir = reports_root / judge_run_id
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    answer = load_answer_run(reports_root, run["fingerprint"]["answer_run"]["run_id"])
    needed = [
        i for i in sample_ids(run_dir, targeted=False) if answer.rows[i]["status"] == "answered"
    ]
    have = load_labels(labels_path(reports_root, judge_run_id))
    missing = [i for i in needed if i not in have]
    if missing:
        raise SpotCheckError(f"label every sample record first; missing: {', '.join(missing)}")
    if not lock_path(reports_root, judge_run_id).exists():
        write_lock(reports_root, judge_run_id, _now())
    from eval.run_judge import main as judge_main

    argv = ["--summarize", judge_run_id, "--out", str(reports_root), "--file", str(dataset_path)]
    return judge_main(argv)


# ---------------------------------------------------------------- discarded output


def discarded_outputs(row: dict) -> list[dict]:
    return [
        c["discarded_model_output"]
        for c in row["pacing"]["calls"]
        if c.get("discarded_model_output")
    ]


def review_discarded(
    answer_run_id: str,
    reports_root: Path,
    labeller: str,
    *,
    ask: Ask = input,
    show: Show = print,
) -> int:
    """Human-only reading of discarded model output; the answer run is read-only."""
    from eval.run_eval import load_results

    rows, _, _ = load_results(reports_root / answer_run_id / "results.jsonl")
    path = labels_dir(reports_root) / DISCARDED_REVIEW
    done = set(load_labels(path))
    for hypothesis, ids in DISCARDED_REVIEW_IDS.items():
        findings = {str(n): f for n, f in enumerate(DISCARDED_FINDINGS[hypothesis], 1)}
        for rid in ids:
            if rid in done:
                continue
            row = rows[rid]
            show("=" * 78)
            show(f"{rid} ({hypothesis}) · {row['question']}")
            show(f"Pipeline: {row['status']} ({(row.get('answer') or {}).get('abstain_source')})")
            for n, output in enumerate(discarded_outputs(row), 1):
                show(f"Discarded output {n}: abstain={output.get('abstain')}")
                for s in output.get("sentences") or []:
                    show(
                        f"  - {s['text']} (factual {s['is_factual']}, cites {', '.join(s['citations']) or 'none'})"
                    )
            legend = ", ".join(f"{k} = {v}" for k, v in findings.items())
            finding = _choice(ask, f"Finding ({legend})", findings)
            append_label(
                path,
                {
                    "id": rid,
                    "hypothesis": hypothesis,
                    "answer_run_id": answer_run_id,
                    "finding": finding,
                    "note": ask("Note: ").strip(),
                    "labeller": labeller,
                    "labelled_at": _now(),
                },
            )
    return 0


# ---------------------------------------------------------------- command line


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("judge_run", nargs="?", help="judge run id")
    parser.add_argument("--labeller", help="your name or initials (labelling modes)")
    parser.add_argument("--targeted", action="store_true")
    parser.add_argument("--agreement", action="store_true")
    parser.add_argument("--discarded", action="store_true")
    parser.add_argument("--answer-run", help="answer run id (--discarded)")
    parser.add_argument("--file", type=Path, help="dev dataset (default eval/dev.jsonl)")
    parser.add_argument("--out", type=Path, help="parent folder of the runs (default eval/reports)")
    args = parser.parse_args(argv)
    root = args.out or REPORTS_DIR
    for value in (args.judge_run, args.answer_run):
        if value and (not RUN_ID.fullmatch(value) or RUN_ID.fullmatch(value).group(1) != "dev"):
            parser.error(f"not a dev run id: {value!r}")
    try:
        if args.discarded:
            if not (args.answer_run and args.labeller) or args.judge_run:
                parser.error("--discarded needs --answer-run and --labeller, and no judge run")
            return review_discarded(args.answer_run, root, args.labeller)
        if not args.judge_run:
            parser.error("give a judge run id")
        dataset_path = authorize_split("dev", args.file)
        if args.agreement:
            return agreement(args.judge_run, root, dataset_path)
        if not args.labeller:
            parser.error("--labeller is required to label")
        return label_run(args.judge_run, root, dataset_path, args.labeller, targeted=args.targeted)
    except SpotCheckError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
