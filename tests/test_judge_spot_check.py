"""Human spot-check helper (scripts/judge_spot_check.py): blind labelling, the targeted
check, locking and agreement, the reading of discarded model output (and who read it), and
runs whose human validation is deferred."""

import builtins
import json
import pathlib
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

import eval.judge_report as jr
import eval.run_judge as rj
import scripts.judge_spot_check as sc
from eval.dataset import EVAL_DIR
from eval.human_labels import (
    READER_AGENT,
    VALIDATION_DEFERRED,
    append_label,
    labels_dir,
    labels_path,
    load_labels,
    lock_path,
)
from tests.judge_fakes import (
    ANSWER_RUN,
    GROQ_KEY,
    JudgeServer,
    build_env,
    rec,
    result_row,
    snapshot,
)
from tests.test_run_judge import backends


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def send(self: httpx.Client, request: httpx.Request, **kwargs) -> httpx.Response:  # noqa: ANN003
        if not isinstance(self._transport, httpx.MockTransport):
            raise AssertionError("spot-check tests must not make HTTP requests")
        return real_send(self, request, **kwargs)

    real_send = httpx.Client.send
    monkeypatch.setattr(httpx.Client, "send", send)


@pytest.fixture
def judged(settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:  # noqa: ANN001
    """A complete judge run whose §6 sample is d002 and d004."""
    keyed = settings.model_copy(update={"groq_api_key": SecretStr(GROQ_KEY)})
    env = build_env(keyed, tmp_path)
    monkeypatch.setattr(rj, "get_settings", lambda: keyed)
    monkeypatch.setattr(rj, "in_spot_check", lambda _run, rid: rid in ("d002", "d004"))
    env |= {"settings": keyed, "server": JudgeServer(), "slept": []}
    argv = ["--file", str(env["dev"]), "--out", str(env["out"]), "--answer-run", ANSWER_RUN]
    assert rj.main(argv, backends=backends(env)) == 0
    (env["judge_dir"],) = [p for p in env["out"].iterdir() if p.name.endswith("_dev_judge")]
    env["judge_id"] = env["judge_dir"].name
    return env


def same_as_judge(prompt: str) -> str:
    """Answers that match the scripted judge's default labels."""
    rules = [
        ("label (present", "p"),
        ("stated in sentences", "0"),
        ("violated?", "n"),
        ("expired_rule_applied_as_current?", "n"),
        ("?", "y"),  # premise_corrected, staleness_flagged, per_scheme_separated
        ("abstention_classification", "n"),
        ("on its own supports", "f"),
        ("together support", "f"),
    ]
    for needle, answer in rules:
        if needle in prompt:
            return answer
    return ""  # the note


def label(env: dict, *, targeted: bool = False, ask=same_as_judge) -> list[str]:  # noqa: ANN001
    shown: list[str] = []
    sc.label_run(
        env["judge_id"], env["out"], env["dev"], "SS", targeted=targeted, ask=ask, show=shown.append
    )
    return shown


def test_labelling_is_blind_to_the_judges_labels(
    judged: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[str] = []
    real_open = builtins.open
    real = {name: getattr(pathlib.Path, name) for name in ("open", "read_text", "read_bytes")}

    def spy_open(file, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        opened.append(Path(str(file)).name)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy_open)
    for name, method in real.items():

        def spy(self, *args, _m=method, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
            opened.append(self.name)
            return _m(self, *args, **kwargs)

        monkeypatch.setattr(pathlib.Path, name, spy)
    shown = label(judged)
    assert "inputs.jsonl" in opened
    assert not {"judgments.jsonl", "summary.json", "summary.md"} & set(opened)
    text = "\n".join(shown)
    assert "Record ID: d002" in text and "Record ID: d004" in text
    assert "judge_error" not in text and "sample" not in text.lower()
    assert "SENTINEL" not in text


def test_labels_are_written_outside_the_judge_folder_and_resume(judged: dict) -> None:
    label(judged)
    path = labels_path(judged["out"], judged["judge_id"])
    assert path.parent.name == "human_labels" and path.parent.parent == judged["out"]
    entries = load_labels(path)
    assert sorted(entries) == ["d002", "d004"]
    entry = entries["d002"]
    assert entry["labeller"] == "SS" and entry["input_sha256"]["behaviour"]
    assert entry["behaviour"]["key_facts"][0] == {"index": 0, "label": "present", "sentences": [0]}
    assert list(entry["citations"]) == ["0"]
    assert "sentences" not in entry["behaviour"]  # makes_factual_claim is not labelled
    assert label(judged) == []  # nothing left to label


def test_a_label_that_fails_the_judges_checks_is_asked_again(judged: dict) -> None:
    """d001 (targeted) has a must_not_contain item: a quote that is not in the answer is
    rejected by the judge's own evidence check, and the record is labelled again."""
    violated = iter(["y", "n"])

    def ask(prompt: str) -> str:
        if "violated?" in prompt:
            return next(violated, "n")
        if "exact quote" in prompt:
            return "a red card"
        return same_as_judge(prompt)

    shown = label(judged, targeted=True, ask=ask)
    rejected = [s for s in shown if s.startswith("Not accepted")]
    assert len(rejected) == 1 and "evidence must quote the answer exactly" in rejected[0]
    entry = load_labels(labels_path(judged["out"], judged["judge_id"], targeted=True))["d001"]
    assert entry["behaviour"]["must_not_contain_violations"] == [
        {"index": 0, "violated": False, "evidence": ""}
    ]


def test_the_targeted_check_labels_only_its_records_once(judged: dict) -> None:
    label(judged)  # the §6 file: d002, d004
    label(judged, targeted=True)
    targeted = load_labels(labels_path(judged["out"], judged["judge_id"], targeted=True))
    # d001 and d003 here; d002 and d004 are reused from the §6 file; d005 abstained
    assert sorted(targeted) == ["d001", "d003"]


def test_agreement_needs_every_sample_record_then_locks(judged: dict) -> None:
    with pytest.raises(sc.SpotCheckError, match="label every sample record"):
        sc.agreement(judged["judge_id"], judged["out"], judged["dev"])
    label(judged)
    label(judged, targeted=True)
    assert sc.agreement(judged["judge_id"], judged["out"], judged["dev"]) == 0
    assert lock_path(judged["out"], judged["judge_id"]).exists()
    summary = json.loads((judged["judge_dir"] / "summary.json").read_text(encoding="utf-8"))
    a = summary["agreement"]
    assert a["locked"] and a["labelled"] == ["d002", "d004"]
    assert a["status"] == "insufficient human validation"  # 4 key facts: n < 10
    assert all(v["a"] == v["n"] for v in a["per_type"].values())
    assert a["per_type"]["key_fact"]["n"] == 4 and a["per_type"]["key_fact"]["wilson95"]
    tg = summary["targeted_h1"]
    assert tg["labelled"] == ["d001", "d002", "d004", "d003"]
    with pytest.raises(sc.SpotCheckError, match="locked"):
        label(judged)


def test_labels_edited_after_the_lock_are_not_used(judged: dict) -> None:
    label(judged)
    sc.agreement(judged["judge_id"], judged["out"], judged["dev"])
    path = labels_path(judged["out"], judged["judge_id"])
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    argv = [
        "--file",
        str(judged["dev"]),
        "--out",
        str(judged["out"]),
        "--summarize",
        judged["judge_id"],
    ]
    assert rj.main(argv) == 0
    summary = json.loads((judged["judge_dir"] / "summary.json").read_text(encoding="utf-8"))
    assert summary["agreement"]["status"] == "not yet assessed"
    assert summary["agreement"]["locked"] is False


def discarded_answer_run(tmp_path: Path) -> tuple[Path, Path]:
    out = tmp_path / "runs"
    run_dir = out / ANSWER_RUN
    run_dir.mkdir(parents=True)
    ids = ["d001", "d016", "d058", "d086", "d098"]
    rows = [result_row(rec(i, "abstain" if i in ("d016", "d098") else "answer")) for i in ids]
    rows[0]["pacing"]["calls"][0]["discarded_model_output"]["sentences"][0]["text"] = "NOT_THESE"
    (run_dir / "results.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    return out, run_dir


def review_entries(out: Path) -> list[dict]:
    review = out / "human_labels" / "discarded_review.jsonl"
    return [json.loads(x) for x in review.read_text(encoding="utf-8").splitlines()]


def test_the_discarded_review_reads_only_its_four_records(tmp_path: Path) -> None:
    out, run_dir = discarded_answer_run(tmp_path)
    before = snapshot(run_dir)
    shown: list[str] = []
    answers = iter(["1", "first note", "2", "", "1", "", "2", ""])
    sc.review_discarded(ANSWER_RUN, out, "SS", ask=lambda _p: next(answers), show=shown.append)
    assert snapshot(run_dir) == before
    text = "\n".join(shown)
    assert "NOT_THESE" not in text and "SENTINEL_DISCARDED" in text
    entries = review_entries(out)
    assert [(e["id"], e["hypothesis"], e["finding"]) for e in entries] == [
        ("d016", "H2b", "off_topic"),
        ("d098", "H2b", "on_topic"),
        ("d058", "H6", "real_content"),
        ("d086", "H6", "nothing_to_work_with"),
    ]
    assert {e["reader"] for e in entries} == {"human"}
    assert not [p for p in out.iterdir() if "judge" in p.name]


def test_an_agent_reading_is_recorded_as_such_with_the_same_vocabulary(tmp_path: Path) -> None:
    out, _ = discarded_answer_run(tmp_path)
    answers = iter(["9", "3", "", "3", "", "2", "", "2", ""])  # "9" is not in the vocabulary
    sc.review_discarded(
        ANSWER_RUN,
        out,
        "agent",
        ask=lambda _p: next(answers),
        show=lambda _s: None,
        reader=READER_AGENT,
    )
    entries = review_entries(out)
    assert [(e["id"], e["finding"], e["reader"]) for e in entries] == [
        ("d016", "no_substantive_content", "agent"),
        ("d098", "no_substantive_content", "agent"),
        ("d058", "nothing_to_work_with", "agent"),
        ("d086", "nothing_to_work_with", "agent"),
    ]


def summarize(env: dict) -> tuple[dict, str]:
    argv = ["--file", str(env["dev"]), "--out", str(env["out"]), "--summarize", env["judge_id"]]
    assert rj.main(argv) == 0
    summary = json.loads((env["judge_dir"] / "summary.json").read_text(encoding="utf-8"))
    return summary, (env["judge_dir"] / "summary.md").read_text(encoding="utf-8")


def test_the_summary_says_who_read_each_discarded_output(judged: dict) -> None:
    entry = {"id": "d058", "hypothesis": "H6", "finding": "nothing_to_work_with", "note": ""}
    append_label(labels_dir(judged["out"]) / "discarded_review.jsonl", entry | {"reader": "agent"})
    summary, md = summarize(judged)
    assert summary["hypotheses"]["H6"]["discarded_review"] == [
        {"id": "d058", "finding": "nothing_to_work_with", "reader": "agent reading, not human"},
        {"id": "d086", "finding": None, "reader": None},
    ]
    assert (
        "- d058 / d086 discarded-output reading: d058 nothing_to_work_with "
        "(agent reading, not human); d086 not read yet"
    ) in md


def test_a_deferred_run_stays_not_assessed_labelled_and_drops_the_targeted_check(
    judged: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jr, "VALIDATION_DEFERRED", {judged["judge_id"]: "SCORING §10, 2026-11-28"})
    summary, md = summarize(judged)
    assert summary["agreement"]["status"] == "not yet assessed"
    assert summary["validation"] == {
        "judge_metrics": "LLM judge only, not human-validated",
        "human_validation_deferred": "SCORING §10, 2026-11-28",
        "targeted_h1_dropped": True,
    }
    assert summary["targeted_h1"]["dropped"] is True
    assert (
        "**Reliability (human agreement, SCORING §6): not yet assessed.** Human validation of "
        "this run is deferred (SCORING §10, 2026-11-28). Every judge-based metric below is "
        "LLM judge only, not human-validated."
    ) in md
    targeted = md.split("## Targeted check (not random)")[1].split("##")[0]
    assert targeted.strip() == "Dropped for this run (SCORING §10, 2026-11-28)."
    assert md.count("Human validation of this run is deferred") == 2  # status + agreement


def test_every_deferred_run_is_named_in_its_scoring_amendment() -> None:
    scoring = (EVAL_DIR / "SCORING.md").read_text(encoding="utf-8")
    assert VALIDATION_DEFERRED
    for run_id, ref in VALIDATION_DEFERRED.items():
        section, date = ref.removeprefix("SCORING §").split(", ")
        heading = f"\n## {section}. Amendment, {date} "
        assert heading in scoring, ref
        amendment = scoring.split(heading)[1].split("\n## ")[0]
        assert f"`{run_id}`" in amendment
        assert "agent reading, not human" in amendment and "deferred" in amendment


def test_people_are_not_asked_whether_a_sentence_makes_a_factual_claim(judged: dict) -> None:
    asked: list[str] = []

    def ask(prompt: str) -> str:
        asked.append(prompt)
        return same_as_judge(prompt)

    label(judged, ask=ask)
    assert asked and not any("factual" in p.lower() for p in asked)
