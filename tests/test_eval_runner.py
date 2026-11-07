"""Eval runner, both modes: artifacts, metrics, resume, summarize, pacing stops, secrets,
test isolation.

A fictional data dir, made-up records, a fake ranked retriever and a scripted LLM stand in
for the real dataset, BGE-M3, Qdrant and Groq. No model, index, API or real eval file is
touched, and any HTTP request fails the test.
"""

import csv
import hashlib
import json
import re
import signal
from datetime import date
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

import eval.dataset as dataset
import eval.run_eval as runner
from app.config import PROJECT_ROOT
from app.llm.provider import LLMError, LLMResponse
from app.retrieval.dense import Retrieval, RetrievedChunk, Scope
from eval.dataset import ConfirmationRefused
from ingestion.sources import COLUMNS as SOURCE_COLUMNS
from tests.rag_fakes import answer_json, payload

DOCS = {"pm_kisan": "doc_kisan", "pmay_g": "doc_gramin", "pmay_u": "doc_urban"}
SCHEME = {"k": "pm_kisan", "g": "pmay_g", "u": "pmay_u"}
U = [f"u{i:02d}" for i in range(1, 13)]
CHUNK_IDS = {"pm_kisan": ["k01", "k02", "k03"], "pmay_g": ["g01", "g02", "g03"], "pmay_u": U}


def rec(n: int, **kw) -> dict:  # noqa: ANN003
    return {
        "id": f"d{n:03d}",
        "question": f"What does rule {n} of Test Scheme Alpha say?",
        "language": "en",
        "script": "Latn",
        "expected_schemes": ["pmay_u"],
        "categories": ["single_fact"],
        "expected_behaviour": "answer",
        "expected_key_facts": ["A fictional fact"],
        "must_not_contain": [],
        "expected_source_docs": ["doc_urban"],
        "gold_chunk_ids": [],
        "needs_verification": False,
        "notes": "",
        "status": "ready",
        "gold_mode": None,
    } | kw


RECORDS = [
    rec(1, gold_chunk_ids=["u03"], gold_mode="any"),
    rec(
        2,
        expected_behaviour="answer_with_staleness",
        expected_schemes=["pm_kisan"],
        expected_source_docs=["doc_kisan"],
        language="hi",
        script="Deva",
        gold_chunk_ids=["k02"],
        gold_mode="any",
    ),
    rec(
        3,
        expected_behaviour="per_scheme",
        expected_schemes=["pmay_u", "pmay_g"],
        expected_source_docs=["doc_urban", "doc_gramin"],
        gold_chunk_ids=["u01", "g02"],
        gold_mode="all",
    ),
    rec(4, gold_chunk_ids=["u11"], gold_mode="any"),
    rec(
        5,
        expected_behaviour="abstain",
        expected_schemes=["pm_kisan"],
        categories=["unanswerable"],
        expected_key_facts=[],
        expected_source_docs=[],
    ),
    rec(
        6,
        expected_behaviour="follow_up",
        categories=["missing_attributes"],
        expected_key_facts=["Asks one thing"],
        expected_source_docs=[],
    ),
    rec(7),  # answerable, not labelled yet
    rec(8, status="draft", needs_verification=True, gold_chunk_ids=["u02"], gold_mode="any"),
]
RANKINGS = {
    RECORDS[0]["question"]: U[:11],  # gold u03 at rank 3
    RECORDS[1]["question"]: ["u01", "g01", "k01", "u02", "g02", "k02"],  # short list, gold at 6
    RECORDS[2]["question"]: ["u01", "u02", "u03", "u04", "u05", "g02", *U[5:10]],
    RECORDS[3]["question"]: U,  # gold u11 at rank 11: outside the top 10
    RECORDS[4]["question"]: ["k01"],
    RECORDS[5]["question"]: ["u01"],
    RECORDS[6]["question"]: U[:3],
    RECORDS[7]["question"]: U[:5],
}
IDS = [r["id"] for r in RECORDS]


class FakeRetriever:
    """Pipeline-shaped results from preset rankings: top_k None -> 8 (the final set)."""

    def __init__(self, fail_at: int | None = None, exc: type[BaseException] = RuntimeError) -> None:
        self.calls: list[tuple[str, int | None]] = []
        self.fail_at, self.exc = fail_at, exc

    def retrieve(self, question: str, scheme=None, top_k: int | None = None) -> Retrieval:  # noqa: ANN001
        self.calls.append((question, top_k))
        if self.fail_at is not None and len(self.calls) == self.fail_at:
            raise self.exc("boom")
        ids = RANKINGS.get(question, [])[: top_k or 8]
        chunks = [
            RetrievedChunk(payload=payload(c, SCHEME[c[0]]), score=1 - i / 100)
            for i, c in enumerate(ids)
        ]
        scope = Scope(mode="unscoped", schemes=sorted(DOCS), per_scheme=True)
        return Retrieval(
            scope=scope, chunks=chunks, queried=sorted(DOCS), hits_per_scheme={}, duration_ms=1.5
        )


def factory(fake: object):  # noqa: ANN201
    return lambda _settings, _indexed, _stack: fake


def never_retrieve(*_args):  # noqa: ANN002, ANN201
    raise AssertionError("must not load a retriever")


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any HTTP request fails the test, unless it goes to an in-process MockTransport."""
    real_send = httpx.Client.send

    def send(self: httpx.Client, request: httpx.Request, **kwargs) -> httpx.Response:  # noqa: ANN003
        if not isinstance(self._transport, httpx.MockTransport):
            raise AssertionError("eval runner tests must not make HTTP requests")
        return real_send(self, request, **kwargs)

    monkeypatch.setattr(httpx.Client, "send", send)


def write_records(path: Path, records: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


@pytest.fixture
def env(settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:  # noqa: ANN001
    """Fictional manifest, chunk files, sources.csv and index_meta.json; dev file; out dir."""
    from ingestion.embed_index import chunks_path
    from ingestion.manifest import ManifestRow, append_row

    for scheme, doc in DOCS.items():
        append_row(
            settings.manifest_csv,
            ManifestRow(
                doc_id=doc,
                scheme_id=scheme,
                document_title=f"Test {doc}",
                version=1,
                source_url=f"https://example.gov.in/{doc}.pdf",
                downloaded_at="2026-11-03T06:00:00+00:00",
                content_hash=doc[-1] * 64,
            ),
        )
        path = chunks_path(settings.processed_dir / doc / "v1")
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps([{"chunk_id": c} for c in CHUNK_IDS[scheme]]), encoding="utf-8")
    with settings.sources_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SOURCE_COLUMNS)
        writer.writeheader()
        for scheme, doc in DOCS.items():
            writer.writerow(
                dict.fromkeys(SOURCE_COLUMNS, "")
                | {
                    "doc_id": doc,
                    "scheme_id": scheme,
                    "document_title": f"Test {doc}",
                    "source_url": f"https://example.gov.in/{doc}.pdf",
                    "doc_type": "guideline",
                    "expect_tables": "false",
                    "ocr": "false",
                    "status": "approved",
                }
            )
    settings.index_meta_path.write_text('{"collection": "test"}', encoding="utf-8")
    monkeypatch.setattr(runner, "get_settings", lambda: settings)
    monkeypatch.setattr(runner, "TEST_RUNS_LOG", tmp_path / "test_runs.log")
    return {
        "settings": settings,
        "dev": write_records(tmp_path / "sets" / "dev.jsonl", RECORDS),
        "out": tmp_path / "runs",
        "log": tmp_path / "test_runs.log",
    }


def run_dirs(out: Path) -> list[Path]:
    return sorted(p for p in out.iterdir() if p.is_dir()) if out.exists() else []


def read(run_dir: Path) -> tuple[dict, list[dict], dict]:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    lines = (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    return run, [json.loads(line) for line in lines], summary


def start(env: dict, fake: FakeRetriever, *extra: str) -> int:
    argv = ["--retrieval-only", "--file", str(env["dev"]), "--out", str(env["out"]), *extra]
    return runner.main(argv, retriever_factory=factory(fake))


# ---------------------------------------------------------------- a full run


def test_retrieval_run_writes_artifacts_and_makes_no_llm_calls(
    env: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import app.llm.provider as provider

    def no_llm(*_args, **_kwargs) -> None:  # noqa: ANN002, ANN003
        raise AssertionError("retrieval-only mode must not create an LLM provider")

    monkeypatch.setattr(provider.GroqProvider, "__init__", no_llm)
    fake = FakeRetriever()
    assert start(env, fake) == 0
    # the pipeline's own retrieval, then the top-10 list for the metrics, per record
    assert fake.calls == [(r["question"], t) for r in RECORDS for t in (None, 10)]

    (run_dir,) = run_dirs(env["out"])
    assert re.fullmatch(r"\d{8}T\d{6}Z_dev_retrieval", run_dir.name)
    run, rows, summary = read(run_dir)
    assert run["status"] == "complete" and run["status_reason"] is None
    assert run["counts"] == {"selected": 8, "completed": 8}
    assert run["mode"] == "retrieval_only" and run["fingerprint"]["selection"] == IDS
    assert set(run["settings"]) == set(runner.RECORDED_SETTINGS)
    assert [r["id"] for r in rows] == IDS

    by_id = {r["id"]: r for r in rows}
    assert by_id["d001"]["metrics"]["first_gold_rank"] == 3
    assert by_id["d001"]["context"] == U[:8] and len(by_id["d001"]["ranked"]) == 10
    assert by_id["d004"]["metrics"]["rr_at_10"] == 0.0  # gold at rank 11
    assert [by_id[i]["excluded"] for i in IDS] == [
        None,
        None,
        None,
        None,
        "no_gold_by_design",
        "no_gold_by_design",
        "unlabelled",
        "draft",
    ]
    assert by_id["d005"]["metrics"] is None and by_id["d007"]["metrics"] is None

    h = summary["retrieval"]["headline"]
    assert h["n"] == 4
    assert h["recall_at_5"] == pytest.approx((1 + 0 + 0.5 + 0) / 4)
    assert h["mrr_at_10"] == pytest.approx((1 / 3 + 1 / 6 + 1 + 0) / 4)
    assert h["gold_in_context"] == pytest.approx(3 / 4)
    assert h["evidence_complete"] == {"n": 1, "value": 1.0}
    assert summary["retrieval"]["excluded"] == {
        "no_gold_by_design": ["d005", "d006"],
        "unlabelled": ["d007"],
        "draft": ["d008"],
    }
    assert summary["retrieval"]["list_lengths"] == {"10": 3, "6": 1}
    assert summary["retrieval"]["short_lists"] == 1
    assert summary["records"] == {"selected": 8, "completed": 8, "missing": []}

    md = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "| all | 4 | 37.5% | 0.375 | 75.0% | 100.0% (n=1) |" in md
    assert "unlabelled: 1 (d007)" in md and "1 shorter than 10" in md
    assert md in capsys.readouterr().out


def test_ids_and_limit_select_records_in_dataset_order(env: dict) -> None:
    assert start(env, FakeRetriever(), "--ids", "d003, d001") == 0
    assert start(env, FakeRetriever(), "--limit", "2") == 0
    first, second = run_dirs(env["out"])
    assert read(first)[0]["fingerprint"]["selection"] == ["d001", "d003"]
    assert read(second)[0]["fingerprint"]["selection"] == ["d001", "d002"]
    assert start(env, FakeRetriever(), "--ids", "d001,d999") == 1
    assert len(run_dirs(env["out"])) == 2  # nothing created for the bad selection


def test_argument_rules(env: dict) -> None:
    for argv in (
        ["--resume", "20261106T101500Z_dev_retrieval", "--ids", "d001"],
        ["--summarize", "../elsewhere"],
        ["--retrieval-only", "--limit", "0"],
        # pacing flags belong to full-mode runs only, and must be positive
        ["--retrieval-only", "--tpm", "100"],
        ["--resume", "20261106T101500Z_dev_retrieval", "--rpd", "5"],
        ["--summarize", "20261106T101500Z_dev_full", "--max-requests", "3"],
        ["--file", str(env["dev"]), "--stop-after-errors", "0"],
        # a resumed run keeps its mode
        ["--resume", "20261106T101500Z_dev_full", "--retrieval-only"],
    ):
        with pytest.raises(SystemExit):
            runner.main(argv, retriever_factory=never_retrieve)


def test_validation_errors_block_the_run(env: dict, tmp_path: Path) -> None:
    bad = write_records(
        tmp_path / "bad" / "dev.jsonl", [rec(1, gold_chunk_ids=["zz"], gold_mode="any")]
    )
    argv = ["--retrieval-only", "--file", str(bad), "--out", str(env["out"])]
    assert runner.main(argv, retriever_factory=never_retrieve) == 1
    assert run_dirs(env["out"]) == []


# ---------------------------------------------------------------- resume


def test_resume_after_a_crash_runs_only_the_missing_records(env: dict) -> None:
    with pytest.raises(RuntimeError, match="boom"):
        start(env, FakeRetriever(fail_at=5))  # first retrieval of the third record
    (run_dir,) = run_dirs(env["out"])
    run, rows, summary = read(run_dir)
    assert run["status"] == "partial" and run["status_reason"] == "error: RuntimeError"
    assert [r["id"] for r in rows] == ["d001", "d002"]
    assert summary["records"]["missing"] == IDS[2:]

    fake = FakeRetriever()
    argv = ["--resume", run_dir.name, "--file", str(env["dev"]), "--out", str(env["out"])]
    assert runner.main(argv, retriever_factory=factory(fake)) == 0
    assert [q for q, _ in fake.calls[::2]] == [r["question"] for r in RECORDS[2:]]
    run, rows, summary = read(run_dir)
    assert run["status"] == "complete" and [r["id"] for r in rows] == IDS
    assert summary["retrieval"]["headline"]["mrr_at_10"] == pytest.approx(0.375)


def test_ctrl_c_leaves_a_partial_run_that_resumes(env: dict) -> None:
    assert start(env, FakeRetriever(fail_at=3, exc=KeyboardInterrupt)) == 130
    (run_dir,) = run_dirs(env["out"])
    run, rows, _ = read(run_dir)
    assert run["status"] == "partial" and run["status_reason"] == "interrupted"
    assert [r["id"] for r in rows] == ["d001"]
    argv = ["--resume", run_dir.name, "--file", str(env["dev"]), "--out", str(env["out"])]
    assert runner.main(argv, retriever_factory=factory(FakeRetriever())) == 0
    assert read(run_dir)[0]["status"] == "complete"


def test_resume_refuses_when_anything_in_the_fingerprint_changed(
    env: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert start(env, FakeRetriever()) == 0
    (run_dir,) = run_dirs(env["out"])
    argv = ["--resume", run_dir.name, "--file", str(env["dev"]), "--out", str(env["out"])]

    def refused(expected_key: str) -> None:
        assert runner.main(argv, retriever_factory=never_retrieve) == 1
        assert expected_key in capsys.readouterr().err

    original = env["dev"].read_bytes()
    env["dev"].write_bytes(original + json.dumps(rec(9)).encode() + b"\n")
    refused("dataset_sha256")
    env["dev"].write_bytes(original)

    settings = env["settings"]
    monkeypatch.setattr(
        runner, "get_settings", lambda: settings.model_copy(update={"retrieval_top_k": 6})
    )
    refused("settings.retrieval_top_k")
    monkeypatch.setattr(runner, "get_settings", lambda: settings)

    from ingestion.embed_index import chunks_path

    chunk_file = chunks_path(settings.processed_dir / "doc_urban" / "v1")
    saved = chunk_file.read_bytes()
    chunk_file.write_bytes(saved + b"\n")
    refused("index.documents.doc_urban.chunks_sha256")
    chunk_file.write_bytes(saved)

    real_code = runner.code_fingerprint
    monkeypatch.setattr(runner, "code_fingerprint", lambda: "changed")
    refused("code_sha256")
    monkeypatch.setattr(runner, "code_fingerprint", real_code)

    assert runner.main(argv, retriever_factory=never_retrieve) == 0  # unchanged: nothing to do


def test_resume_drops_an_incomplete_last_line_and_refuses_a_damaged_file(env: dict) -> None:
    with pytest.raises(RuntimeError):
        start(env, FakeRetriever(fail_at=5))
    (run_dir,) = run_dirs(env["out"])
    results = run_dir / "results.jsonl"
    with results.open("ab") as f:
        f.write(b'{"id": "d00')  # a crash while writing the third line
    argv = ["--resume", run_dir.name, "--file", str(env["dev"]), "--out", str(env["out"])]
    assert runner.main(argv, retriever_factory=factory(FakeRetriever())) == 0
    run, rows, _ = read(run_dir)
    assert [r["id"] for r in rows] == IDS and run["status"] == "complete"
    assert run["repairs"][0]["dropped_incomplete_line_bytes"] == len(b'{"id": "d00')

    results.write_bytes(b"not json\n" + results.read_bytes())
    assert runner.main(argv, retriever_factory=never_retrieve) == 1


def test_latest_line_for_an_id_wins(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    path.write_bytes(b'{"id": "d001", "v": 1}\n{"id": "d001", "v": 2}\n{"id": "d0')
    rows, lines, partial = runner.load_results(path)
    assert rows == {"d001": {"id": "d001", "v": 2}} and len(lines) == 2
    assert partial == len(b'{"id": "d0')


# ---------------------------------------------------------------- summarize, secrets, helpers


def test_summarize_reproduces_the_summary_files_byte_for_byte(
    env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert start(env, FakeRetriever()) == 0
    (run_dir,) = run_dirs(env["out"])
    files = ("summary.json", "summary.md")
    original = {name: (run_dir / name).read_bytes() for name in files}
    # A later clock: any timestamp written into a summary would change its bytes.
    monkeypatch.setattr(runner, "_now", lambda: "2099-01-01T00:00:00+00:00")
    argv = ["--summarize", run_dir.name, "--out", str(env["out"])]
    for _ in range(2):  # rebuilt from scratch, twice, without retrieval
        for name in files:
            (run_dir / name).unlink()
        assert runner.main(argv, retriever_factory=never_retrieve) == 0
        assert {name: (run_dir / name).read_bytes() for name in files} == original


def test_run_files_never_contain_a_secret(
    env: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    secret = "gsk_fictional_secret_value_1234567890"
    settings = env["settings"].model_copy(update={"groq_api_key": SecretStr(secret)})
    monkeypatch.setattr(runner, "get_settings", lambda: settings)
    assert start(env, FakeRetriever()) == 0
    (run_dir,) = run_dirs(env["out"])
    for path in run_dir.iterdir():
        assert secret not in path.read_text(encoding="utf-8"), path.name
    target = tmp_path / "leak.json"
    with pytest.raises(runner.RunError, match="secret"):
        runner.write_json(target, {"note": f"key {secret}"}, [secret])
    assert not target.exists()


def test_replace_retries_while_another_process_holds_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_replace, failures, waits = runner.os.replace, [2], []

    def flaky_replace(src: Path, dst: Path) -> None:
        if failures[0]:
            failures[0] -= 1
            raise PermissionError("[WinError 5] Access is denied")
        real_replace(src, dst)

    monkeypatch.setattr(runner.os, "replace", flaky_replace)
    tmp, target = tmp_path / "run.json.tmp", tmp_path / "run.json"
    tmp.write_text("{}", encoding="utf-8")
    runner.replace_file(tmp, target, sleep=waits.append)
    assert target.read_text(encoding="utf-8") == "{}" and waits == [0.05, 0.1]

    failures[0] = 99
    tmp.write_text("{}", encoding="utf-8")
    with pytest.raises(PermissionError):  # a lasting lock is not hidden
        runner.replace_file(tmp, target, sleep=waits.append)


def test_cached_embedder_embeds_each_question_once() -> None:
    calls: list[str] = []

    class Inner:
        def embed_query(self, text: str) -> str:
            calls.append(text)
            return f"vector:{text}"

    cached = runner.CachedEmbedder(Inner())
    assert cached.embed_query("a") == cached.embed_query("a") == "vector:a"
    assert cached.embed_query("b") == "vector:b" and calls == ["a", "b"]


def test_fingerprint_diff_names_nested_keys() -> None:
    old = {"a": 1, "b": {"c": 2, "d": [1, 2]}, "e": 0}
    new = {"a": 1, "b": {"c": 3, "d": [1, 2]}, "f": 0}
    assert runner.fingerprint_diff(old, new) == ["b.c", "e", "f"]


# ---------------------------------------------------------------- test-split isolation


def held_out(tmp_path: Path) -> Path:
    records = [r | {"id": "t" + r["id"][1:]} for r in RECORDS]
    return write_records(tmp_path / "held" / "t.jsonl", records)


def snapshot(root: Path) -> dict:
    return {
        p: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }


def test_test_split_path_rules_are_checked_before_asking(
    env: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dataset, "confirm_test_split", lambda: pytest.fail("must not ask"))
    held = held_out(tmp_path)
    outside = str(tmp_path / "test_runs")
    for argv in (
        ["--retrieval-only", "--split", "test", "--file", str(held)],  # no --out
        [
            "--retrieval-only",
            "--split",
            "test",
            "--file",
            str(held),
            "--out",
            str(PROJECT_ROOT / "eval"),
        ],
        ["--retrieval-only", "--split", "test", "--file", "eval/held_out.jsonl", "--out", outside],
        ["--retrieval-only", "--split", "test", "--out", outside],  # no --file
    ):
        with pytest.raises(SystemExit):
            runner.main(argv, retriever_factory=never_retrieve)
    with pytest.raises(SystemExit):  # a test run id with --split dev is refused unopened
        runner.main(
            ["--summarize", "20261106T101500Z_test_retrieval"], retriever_factory=never_retrieve
        )


def test_refused_confirmation_reads_and_writes_nothing(
    env: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held, out = held_out(tmp_path), tmp_path / "test_runs"

    def refuse() -> None:
        raise ConfirmationRefused("not confirmed")

    monkeypatch.setattr(dataset, "confirm_test_split", refuse)
    monkeypatch.setattr(runner, "get_settings", lambda: pytest.fail("nothing may load"))
    argv = ["--retrieval-only", "--split", "test", "--file", str(held), "--out", str(out)]
    assert runner.main(argv, retriever_factory=never_retrieve) == 2
    assert not out.exists() and not env["log"].exists()


def test_confirmed_test_run_writes_only_outside_the_repo(
    env: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held, out = held_out(tmp_path), tmp_path / "test_runs"
    events: list = []
    real_read_bytes = Path.read_bytes

    def read_bytes(self: Path) -> bytes:
        events.append(("read", self.name))
        return real_read_bytes(self)

    repo_eval = snapshot(PROJECT_ROOT / "eval")  # taken before read_bytes is instrumented
    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    monkeypatch.setattr(dataset, "confirm_test_split", lambda: events.append("confirm"))
    argv = ["--retrieval-only", "--split", "test", "--file", str(held), "--out", str(out)]
    assert runner.main(argv, retriever_factory=factory(FakeRetriever())) == 0
    assert events[0] == "confirm" and events.index("confirm") < events.index(("read", "t.jsonl"))

    (run_dir,) = run_dirs(out)
    assert re.fullmatch(r"\d{8}T\d{6}Z_test_retrieval", run_dir.name)
    assert read(run_dir)[0]["fingerprint"]["selection"] == ["t" + i[1:] for i in IDS]
    monkeypatch.setattr(Path, "read_bytes", real_read_bytes)
    assert snapshot(PROJECT_ROOT / "eval") == repo_eval  # nothing written inside the repository

    (line,) = env["log"].read_text(encoding="utf-8").splitlines()
    assert re.fullmatch(
        r"\S+ event=start run_id=\d{8}T\d{6}Z_test_retrieval mode=retrieval_only "
        r"commit=\S+ records=8",
        line,
    )
    assert "Test Scheme" not in line and str(tmp_path) not in line  # content-free

    monkeypatch.setattr(dataset, "confirm_test_split", lambda: None)
    argv = ["--split", "test", "--file", str(held), "--out", str(out), "--summarize", run_dir.name]
    assert runner.main(argv, retriever_factory=never_retrieve) == 0
    assert "event=summarize" in env["log"].read_text(encoding="utf-8")


# ---------------------------------------------------------------- full mode (answers, no judge)


class Clock:
    """Fake monotonic clock: sleeping advances it, so pacing waits cost no real time."""

    def __init__(self, on_sleep=None) -> None:  # noqa: ANN001
        self.now = 0.0
        self.on_sleep = on_sleep

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        if self.on_sleep:
            self.on_sleep()


def rate_headers(**kw: str) -> dict[str, str]:
    return {
        "status": "200",
        "limit_requests": "1000",
        "limit_tokens": "8000",
        "remaining_requests": "900",
        "remaining_tokens": "7900",
        "reset_requests": "2h",
        "reset_tokens": "1s",
        "retry_after": "unavailable",
    } | kw


def asked(messages: list[dict]) -> str:
    return messages[1]["content"].split("\n", 1)[0].removeprefix("Question: ")


class AnswerLLM:
    """Answers from the first passage it is given, and abstains on the abstain record
    (d005). `script` maps a question to outputs used first (an Exception is raised)."""

    model = "fake-llm"

    def __init__(self, script=None, headers=None, on_call=None) -> None:  # noqa: ANN001
        self.script = {q: list(v) for q, v in (script or {}).items()}
        self.headers = headers or rate_headers()
        self.on_call = on_call
        self.messages: list[list[dict]] = []
        self.closed = False

    def complete_json(self, messages: list[dict], schema: dict, name: str) -> LLMResponse:
        self.messages.append(messages)
        question = asked(messages)
        if self.on_call:
            self.on_call(question)
        queued = self.script.get(question)
        if queued:
            out = queued.pop(0)
            if isinstance(out, Exception):
                raise out
        if question == RECORDS[4]["question"]:
            content = answer_json(abstain=True, reason="not in the passages")
        else:
            first = re.search(r"\[chunk_id: (\S+)\]", messages[1]["content"]).group(1)
            content = answer_json(("Members get a blue card.", True, [first]))
        return LLMResponse(
            content=content,
            model=self.model,
            latency_s=0.2,
            prompt_tokens=1500,
            completion_tokens=300,
            reasoning_tokens=100,
            finish_reason="stop",
            rate_limits=[dict(self.headers)],
        )

    def close(self) -> None:
        self.closed = True

    def questions(self) -> list[str]:
        return [asked(m) for m in self.messages]


def fake_lookup(_retriever: object, _settings: object):  # noqa: ANN201
    return lambda ids: {i: payload(i, SCHEME[i[0]]) for i in ids if i[:1] in SCHEME}


def backends(fake: FakeRetriever, llm: AnswerLLM, clock: Clock | None = None) -> runner.Backends:
    clock = clock or Clock()
    return runner.Backends(
        retriever=factory(fake),
        llm=lambda _settings: llm,
        lookup=fake_lookup,
        clock=clock,
        sleep=clock.sleep,
        logging=lambda _settings: None,  # global logging is set up only where a test needs it
    )


def start_full(env: dict, fake: FakeRetriever, llm: AnswerLLM, *extra: str, clock=None) -> int:  # noqa: ANN001
    argv = ["--file", str(env["dev"]), "--out", str(env["out"]), *extra]
    return runner.main(argv, backends=backends(fake, llm, clock))


def resume_full(env: dict, run_dir: Path, fake: FakeRetriever, llm: AnswerLLM) -> int:
    argv = ["--resume", run_dir.name, "--file", str(env["dev"]), "--out", str(env["out"])]
    return runner.main(argv, backends=backends(fake, llm))


def set_notice(settings, doc_id: str, text: str) -> None:  # noqa: ANN001
    with settings.sources_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if row["doc_id"] == doc_id:
            row["staleness_notice"] = text
    with settings.sources_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SOURCE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def test_full_run_answers_checks_and_paces_every_record(
    env: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    set_notice(env["settings"], "doc_urban", "Fictional notice: this period has ended.")
    fake, llm = FakeRetriever(), AnswerLLM()
    assert start_full(env, fake, llm) == 0
    # the answer path's own retrieval, then the top-10 list for the metrics, per record
    assert fake.calls == [(r["question"], t) for r in RECORDS for t in (None, 10)]
    assert llm.questions() == [r["question"] for r in RECORDS] and llm.closed

    (run_dir,) = run_dirs(env["out"])
    assert re.fullmatch(r"\d{8}T\d{6}Z_dev_full", run_dir.name)
    run, rows, summary = read(run_dir)
    assert run["mode"] == "full" and run["status"] == "complete"
    assert run["counts"] == {"selected": 8, "completed": 8, "errors": 0}
    assert set(run["settings"]) == {*runner.RECORDED_SETTINGS, *runner.RECORDED_LLM_SETTINGS}
    assert run["pacing"] == {
        "tpm": 8000,
        "rpd": 1000,
        "max_requests": None,
        "output_tokens": 2048,
        "stop_after_errors": 3,
    }
    assert set(run["fingerprint"]["llm"]) == {
        *runner.LLM_FINGERPRINT_SETTINGS,
        "prompt_sha256",
        "notices_sha256",
    }
    assert run["today"] == date.today().isoformat()
    assert f"Today's date is {run['today']}." in llm.messages[0][0]["content"]

    by_id = {r["id"]: r for r in rows}
    assert [by_id[i]["status"] for i in IDS] == ["answered"] * 4 + ["abstained"] + ["answered"] * 3
    d001 = by_id["d001"]
    assert d001["metrics"]["first_gold_rank"] == 3 and d001["context"] == U[:8]
    assert d001["answer"]["sentences"][0]["chunk_ids"] == ["u01"]
    assert "retrieval" not in d001["answer"] and d001["answer"]["model"] == "fake-llm"
    assert d001["answer"]["notices"] == [
        {"doc_id": "doc_urban", "text": "Fictional notice: this period has ended."}
    ]
    assert d001["provisional"]["abstention"]["classification"] == "non_abstention"
    assert d001["pacing"]["requests"] == 1 and d001["pacing"]["calls"][0]["prompt_tokens"] == 1500
    assert d001["timings_ms"]["llm"] == 200.0
    assert by_id["d003"]["provisional"]["schemes"]["missing"] == ["pmay_g"]  # per_scheme record
    assert by_id["d005"]["answer"]["abstain_source"] == "model"

    assert summary["retrieval"]["headline"]["mrr_at_10"] == pytest.approx(0.375)  # as Phase A
    a = summary["answers"]
    assert a["overall"] == {
        "n": 7,  # ready records; d008 is a draft
        "answered": 6,
        "abstained": 1,
        "error": 0,
        "abstained_by_source": {"model": 1},
        "blocking": {},
        "must_not_contain_literal": 0,
        "notices_shown": 6,
    }
    assert a["drafts"]["n"] == 1
    ab = a["abstention"]
    assert (ab["population"], ab["tp"], ab["fp"], ab["fn"], ab["tn"]) == (6, 1, 0, 0, 5)
    assert ab["precision"] == ab["recall"] == 1.0
    assert a["follow_up"]["answered"] == ["d006"]
    assert a["operational"]["requests"] == 8 and a["operational"]["latency_ms"]["n"] == 8
    text = json.dumps(summary)
    assert "pass_rate" not in text and "behaviour_pass" not in text  # no verdicts before 5d

    spot = json.loads((run_dir / "spot_check.json").read_text(encoding="utf-8"))
    expected = [i for i in IDS if by_id[i]["status"] == "answered"]
    expected = [i for i in expected if runner.in_spot_check(run_dir.name, i)]
    assert [e["id"] for e in spot["entries"]] == expected
    assert all(
        e["judge"] is None and e["human"] == {"verdict": None, "note": None}
        for e in spot["entries"]
    )

    md = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "Mode: full (answers generated; provisional code-only checks, no judge)" in md
    assert "| all | 7 | 6 | 1 | 0 | 0 | 0 | 6 |" in md
    assert "Precision: 1/1 (100.0%) · Recall: 1/1 (100.0%)" in md and "## Operational" in md
    assert md in capsys.readouterr().out


def test_full_summary_is_reproducible_byte_for_byte(env: dict) -> None:
    assert start_full(env, FakeRetriever(), AnswerLLM()) == 0
    (run_dir,) = run_dirs(env["out"])
    files = ("summary.json", "summary.md", "spot_check.json")
    original = {name: (run_dir / name).read_bytes() for name in files}
    argv = ["--summarize", run_dir.name, "--out", str(env["out"])]
    for _ in range(2):
        assert runner.main(argv, retriever_factory=never_retrieve) == 0
        assert {name: (run_dir / name).read_bytes() for name in files} == original


def test_spot_check_sample_is_reproducible_and_keeps_recorded_verdicts(tmp_path: Path) -> None:
    ids = [f"d{n:03d}" for n in range(1, 400)]
    sampled = [
        i for i in ids if int(hashlib.sha256(f"RUN:{i}".encode()).hexdigest(), 16) % 100 < 20
    ]
    assert [i for i in ids if runner.in_spot_check("RUN", i)] == sampled  # SCORING §6 rule
    assert 0.15 < len(sampled) / len(ids) < 0.25
    first, second, third = sampled[:3]
    outside = next(i for i in ids if i not in sampled)

    def answered(rid: str, status: str = "answered") -> dict:
        return {
            "id": rid,
            "status": status,
            "record_status": "ready",
            "expected_behaviour": "answer",
            "question": f"Question {rid}?",
            "answer": {
                "notices": [],
                "sentences": [
                    {
                        "text": "S.",
                        "is_factual": True,
                        "citation_numbers": [1],
                        "scheme_id": "pmay_u",
                    }
                ],
                "citations": [
                    {
                        "number": 1,
                        "chunk_id": "u01",
                        "doc_id": "doc_urban",
                        "document_title": "Test",
                        "section": "Test section",
                        "page_start": 1,
                        "page_end": 1,
                    }
                ],
            },
        }

    run = {"run_id": "RUN", "fingerprint": {"selection": [third, first, second, outside]}}
    rows = {first: answered(first), second: answered(second, "error"), outside: answered(outside)}
    runner.update_spot_check(tmp_path, run, rows, [])
    path = tmp_path / "spot_check.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert [e["id"] for e in data["entries"]] == [first]  # errors and unsampled ids stay out
    data["entries"][0]["human"] = {"verdict": "agree", "note": "checked"}
    path.write_text(json.dumps(data), encoding="utf-8")

    rows |= {second: answered(second), third: answered(third)}  # a resume answered them
    runner.update_spot_check(tmp_path, run, rows, [])
    data = json.loads(path.read_text(encoding="utf-8"))
    assert [e["id"] for e in data["entries"]] == [third, first, second]  # selection order
    assert data["entries"][1]["human"] == {"verdict": "agree", "note": "checked"}


def test_provider_errors_are_recorded_and_resume_reruns_them_on_the_same_day(
    env: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    q2 = RECORDS[1]["question"]
    llm = AnswerLLM(script={q2: [LLMError("Groq HTTP 503: unavailable")]})
    assert start_full(env, FakeRetriever(), llm) == runner.EXIT_STOPPED
    (run_dir,) = run_dirs(env["out"])
    run, rows, summary = read(run_dir)
    assert run["status"] == "partial"
    assert run["status_reason"] == "provider errors: --resume re-runs those records"
    assert run["counts"] == {"selected": 8, "completed": 7, "errors": 1}
    assert {r["id"]: r["status"] for r in rows}["d002"] == "error"
    assert rows[1]["pacing"]["requests"] == 4  # the provider may have tried 1 + 3 retries
    assert summary["records"]["errors"] == ["d002"] and summary["answers"]["errors"] == ["d002"]
    assert f"--resume {run_dir.name}" in capsys.readouterr().err

    run["today"] = "2026-01-15"  # a run started on an earlier day keeps that day
    (run_dir / "run.json").write_text(json.dumps(run), encoding="utf-8")
    again = AnswerLLM()
    assert resume_full(env, run_dir, FakeRetriever(), again) == 0
    assert again.questions() == [q2]  # only the error record runs again
    assert "Today's date is 2026-01-15." in again.messages[0][0]["content"]
    run, rows, summary = read(run_dir)
    assert run["status"] == "complete" and run["counts"]["errors"] == 0
    assert len(rows) == 9 and rows[-1]["id"] == "d002"  # appended; the latest line wins
    assert summary["records"]["errors"] == [] and summary["answers"]["overall"]["error"] == 0


def test_a_persistent_429_stops_the_run_and_resume_continues(env: dict) -> None:
    q2 = RECORDS[1]["question"]
    limited = LLMError(
        "Groq HTTP 429: Rate limit reached on tokens per minute (TPM): Limit 8000, Used 7900, "
        "Requested 4100. Please try again in 30s."
    )
    llm = AnswerLLM(script={q2: [limited]})
    assert start_full(env, FakeRetriever(), llm) == runner.EXIT_STOPPED
    assert llm.questions() == [r["question"] for r in RECORDS[:2]]  # stopped right after d002
    (run_dir,) = run_dirs(env["out"])
    run, rows, summary = read(run_dir)
    assert run["status"] == "partial"
    assert run["status_reason"] == (  # sanitized diagnostics, not the provider's text
        "persistent HTTP 429 rate limited (tokens per minute: limit 8000, used 7900, "
        "requested 4100; retry in 30 s), 4 attempt(s)"
    )
    assert [(r["id"], r["status"]) for r in rows] == [("d001", "answered"), ("d002", "error")]
    assert rows[1]["error"]["persistent_429"] and rows[1]["error"]["retries"] == 3
    assert rows[1]["pacing"]["calls"][0]["error"] == rows[1]["error"]
    assert rows[1]["answer"]["error"] == run["status_reason"].removeprefix("persistent ")
    assert summary["records"]["missing"] == IDS[2:]

    again = AnswerLLM()
    assert resume_full(env, run_dir, FakeRetriever(), again) == 0
    assert again.questions() == [r["question"] for r in RECORDS[1:]]
    assert read(run_dir)[0]["status"] == "complete"


def test_max_requests_stops_before_a_record_and_says_how_to_resume(
    env: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    assert start_full(env, FakeRetriever(), AnswerLLM(), "--max-requests", "3") == 3
    (run_dir,) = run_dirs(env["out"])
    run, rows, _ = read(run_dir)
    assert [r["id"] for r in rows] == ["d001", "d002"]  # a third record could need 2 more
    assert run["status_reason"] == "request budget: --max-requests 3 would be exceeded (2 used)"
    assert run["pacing"]["max_requests"] == 3
    assert f"Resume with: uv run python -m eval.run_eval --resume {run_dir.name}" in (
        capsys.readouterr().err
    )


def test_daily_request_headers_stop_the_run_with_the_reset_time(
    env: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    llm = AnswerLLM(headers=rate_headers(remaining_requests="1", reset_requests="7m30s"))
    assert start_full(env, FakeRetriever(), llm) == runner.EXIT_STOPPED
    run, rows, _ = read(run_dirs(env["out"])[0])
    assert [r["id"] for r in rows] == ["d001"]
    assert run["status_reason"] == (
        "request budget: daily request limit: 1 remaining (resets in 7m30s)"
    )
    assert "The daily request limit resets at about" in capsys.readouterr().err


def test_consecutive_provider_errors_stop_the_run(env: dict) -> None:
    errors = {r["question"]: [LLMError("Groq HTTP 503: unavailable")] for r in RECORDS}
    llm = AnswerLLM(script=errors)
    assert start_full(env, FakeRetriever(), llm, "--stop-after-errors", "2") == 3
    run, rows, _ = read(run_dirs(env["out"])[0])
    assert [(r["id"], r["status"]) for r in rows] == [("d001", "error"), ("d002", "error")]
    assert run["status_reason"] == "2 provider errors in a row"


def test_token_waits_count_in_wall_time_but_not_in_latency(env: dict) -> None:
    clock = Clock()
    llm = AnswerLLM(headers=rate_headers(remaining_tokens="100", reset_tokens="30s"))
    assert start_full(env, FakeRetriever(), llm, "--ids", "d001,d002,d003", clock=clock) == 0
    _, rows, summary = read(run_dirs(env["out"])[0])
    assert [r["pacing"]["wait_s"] for r in rows] == [0, 31.0, 31.0]  # reset 30 s + 1 s
    assert [r["timings_ms"]["wall"] for r in rows] == [0.0, 31000.0, 31000.0]
    op = summary["answers"]["operational"]
    assert op["pacing_wait_s"] == 62.0 and op["wall_s"] == 62.0
    assert op["latency_ms"]["p95"] == pytest.approx(201.5)  # 1.5 ms retrieval + 200 ms LLM


def test_ctrl_c_finishes_the_current_record_then_stops(env: dict) -> None:
    original = signal.getsignal(signal.SIGINT)

    def press_ctrl_c(question: str) -> None:
        if question == RECORDS[1]["question"]:
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)

    assert start_full(env, FakeRetriever(), AnswerLLM(on_call=press_ctrl_c)) == 130
    run, rows, _ = read(run_dirs(env["out"])[0])
    assert [r["id"] for r in rows] == ["d001", "d002"]  # d002 was finished and written
    assert run["status"] == "partial" and run["status_reason"] == "interrupted"
    assert signal.getsignal(signal.SIGINT) is original  # the handler is restored


def test_a_second_ctrl_c_stops_at_once(env: dict) -> None:
    def press_twice(question: str) -> None:
        if question == RECORDS[1]["question"]:
            handler = signal.getsignal(signal.SIGINT)
            handler(signal.SIGINT, None)
            handler(signal.SIGINT, None)

    assert start_full(env, FakeRetriever(), AnswerLLM(on_call=press_twice)) == 130
    run, rows, _ = read(run_dirs(env["out"])[0])
    assert [r["id"] for r in rows] == ["d001"] and run["status_reason"] == "interrupted"


def test_ctrl_c_during_a_pacing_wait_stops_before_the_call(env: dict) -> None:
    clock = Clock(on_sleep=lambda: signal.getsignal(signal.SIGINT)(signal.SIGINT, None))
    llm = AnswerLLM(headers=rate_headers(remaining_tokens="100", reset_tokens="30s"))
    assert start_full(env, FakeRetriever(), llm, clock=clock) == 130
    run, rows, _ = read(run_dirs(env["out"])[0])
    assert [r["id"] for r in rows] == ["d001"] and len(llm.messages) == 1  # d002 never called
    assert run["status_reason"] == "interrupted"


def test_full_mode_without_an_api_key_writes_nothing(
    env: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = env["settings"].model_copy(update={"groq_api_key": None})
    monkeypatch.setattr(runner, "get_settings", lambda: settings)
    argv = ["--file", str(env["dev"]), "--out", str(env["out"])]
    # the real provider class: it refuses before creating any HTTP client
    assert runner.main(argv, retriever_factory=never_retrieve) == 1
    assert "GROQ_API_KEY is not set" in capsys.readouterr().err
    assert run_dirs(env["out"]) == []


def test_full_resume_refuses_changed_llm_settings_prompt_or_notices(
    env: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(RuntimeError, match="boom"):
        start_full(env, FakeRetriever(fail_at=5), AnswerLLM())
    (run_dir,) = run_dirs(env["out"])
    settings = env["settings"]

    def refused(*keys: str) -> None:
        assert resume_full(env, run_dir, FakeRetriever(), AnswerLLM()) == 1
        err = capsys.readouterr().err
        assert all(key in err for key in keys), err

    for update, keys in (
        ({"llm_prompt_version": "answer_v1"}, ("llm.llm_prompt_version", "llm.prompt_sha256")),
        ({"llm_reasoning_effort": "high"}, ("llm.llm_reasoning_effort",)),
        ({"groq_model": "openai/gpt-oss-20b"}, ("llm.groq_model",)),
    ):
        monkeypatch.setattr(runner, "get_settings", lambda u=update: settings.model_copy(update=u))
        refused(*keys)
    monkeypatch.setattr(runner, "get_settings", lambda: settings)
    set_notice(settings, "doc_urban", "Fictional notice: this period has ended.")
    refused("llm.notices_sha256")
    set_notice(settings, "doc_urban", "")
    assert resume_full(env, run_dir, FakeRetriever(), AnswerLLM()) == 0


def test_full_run_files_never_contain_a_secret(env: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "gsk_fictional_secret_value_1234567890"
    settings = env["settings"].model_copy(update={"groq_api_key": SecretStr(secret)})
    monkeypatch.setattr(runner, "get_settings", lambda: settings)
    errors = {RECORDS[1]["question"]: [LLMError("Groq HTTP 503: unavailable")]}
    assert start_full(env, FakeRetriever(), AnswerLLM(script=errors)) == runner.EXIT_STOPPED
    # a provider error echoing the key: its text is never kept, so the run just records it
    leak = {RECORDS[0]["question"]: [LLMError(f"Groq HTTP 500: echo {secret}")]}
    assert start_full(env, FakeRetriever(), AnswerLLM(script=leak)) == runner.EXIT_STOPPED
    for run_dir in run_dirs(env["out"]):
        for path in run_dir.iterdir():
            assert secret not in path.read_text(encoding="utf-8"), path.name
    # and if a configured secret still reached a write, the write is refused
    target = env["out"] / "leak.json"
    with pytest.raises(runner.RunError, match="secret"):
        runner.write_json(target, {"note": "key plainfictionalvalue"}, ["plainfictionalvalue"])
    assert not target.exists()


def test_confirmed_full_test_run_stays_outside_the_repo_and_logs_the_prompt(
    env: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held, out = held_out(tmp_path), tmp_path / "test_runs"
    monkeypatch.setattr(dataset, "confirm_test_split", lambda: None)
    repo_eval = snapshot(PROJECT_ROOT / "eval")
    argv = ["--split", "test", "--file", str(held), "--out", str(out)]
    assert runner.main(argv, backends=backends(FakeRetriever(), AnswerLLM())) == 0
    (run_dir,) = run_dirs(out)
    assert re.fullmatch(r"\d{8}T\d{6}Z_test_full", run_dir.name)
    assert (run_dir / "spot_check.json").exists()
    assert snapshot(PROJECT_ROOT / "eval") == repo_eval
    (line,) = env["log"].read_text(encoding="utf-8").splitlines()
    assert re.fullmatch(
        r"\S+ event=start run_id=\S+_test_full mode=full commit=\S+ records=8 prompt=answer_v2",
        line,
    )


# ---------------------------------------------------------------- provider error redaction

# Fictional values, shaped like the real ones.
GROQ_KEY = "gsk_" + "Fictional" * 5 + "Key0"  # the configured key
ORG, PROJECT, ACCOUNT = "org_01fictional9xyz", "proj_02fictional8abc", "acct_7fictional3"
OTHER_KEY = "gsk_FictionalOtherKey1234567890abcdefXYZ"
SENSITIVE = (GROQ_KEY, ORG, PROJECT, ACCOUNT, OTHER_KEY)
DIAGNOSTICS = (
    "HTTP 429 rate limited (tokens per day: limit 200000, used 199500, requested 4500; "
    "retry in 123.5 s), 4 attempt(s)"
)


def groq_429(request: httpx.Request) -> httpx.Response:
    """A persistent Groq-style 429 whose body names the organisation, project, account
    and a key; the response headers are the documented rate-limit headers."""
    assert request.headers["authorization"] == f"Bearer {GROQ_KEY}"
    message = (
        f"Rate limit reached for model `openai/gpt-oss-120b` in organization `{ORG}` "
        f"project `{PROJECT}` account `{ACCOUNT}` (key {OTHER_KEY}) on tokens per day (TPD): "
        "Limit 200000, Used 199500, Requested 4500. Please try again in 2m3.5s."
    )
    body = {"error": {"message": message, "type": "tokens", "code": "rate_limit_exceeded"}}
    headers = {
        "retry-after": "1",
        "x-ratelimit-limit-requests": "1000",
        "x-ratelimit-limit-tokens": "8000",
        "x-ratelimit-remaining-requests": "990",
        "x-ratelimit-remaining-tokens": "0",
        "x-ratelimit-reset-requests": "2h",
        "x-ratelimit-reset-tokens": "7.5s",
    }
    return httpx.Response(429, json=body, headers=headers)


@pytest.fixture
def restore_logging():  # noqa: ANN201
    import logging

    import structlog

    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers = handlers
    root.setLevel(level)
    structlog.reset_defaults()


def test_provider_error_bodies_never_reach_files_logs_or_the_console(
    env: dict,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    restore_logging: None,
) -> None:
    from app.llm.provider import GroqProvider

    settings = env["settings"].model_copy(update={"groq_api_key": SecretStr(GROQ_KEY)})
    monkeypatch.setattr(runner, "get_settings", lambda: settings)

    def provider(s) -> GroqProvider:  # noqa: ANN001
        return GroqProvider(s, transport=httpx.MockTransport(groq_429), sleep=lambda _s: None)

    # Precondition: the provider's own error does carry the identifiers.
    with pytest.raises(LLMError, match=ORG):
        provider(settings).complete_json([{"role": "user", "content": "x"}], {}, "rag_answer")

    clock = Clock()
    real = runner.Backends(
        retriever=factory(FakeRetriever()),
        llm=provider,
        lookup=fake_lookup,
        clock=clock,
        sleep=clock.sleep,
    )  # the real logging set-up, as a live run uses it
    argv = ["--file", str(env["dev"]), "--out", str(env["out"])]
    assert runner.main(argv, backends=real) == runner.EXIT_STOPPED
    (run_dir,) = run_dirs(env["out"])
    resume = ["--resume", run_dir.name, "--file", str(env["dev"]), "--out", str(env["out"])]
    assert runner.main(resume, backends=real) == runner.EXIT_STOPPED  # resumed: same again

    out = capsys.readouterr()
    files = {p.name: p.read_text(encoding="utf-8") for p in run_dir.iterdir()}
    for name, text in {**files, "stdout": out.out, "stderr": out.err}.items():
        leaked = [s for s in SENSITIVE if s in text]
        assert not leaked, f"{name} contains {leaked}"
        assert "organization" not in text and "rate_limit_exceeded" not in text, name

    run, rows, summary = read(run_dir)
    assert run["status_reason"] == f"persistent {DIAGNOSTICS}"
    assert summary["status_reason"] == run["status_reason"]
    assert [(r["id"], r["status"]) for r in rows] == [("d001", "error"), ("d001", "error")]
    assert rows[-1]["answer"]["error"] == DIAGNOSTICS
    assert rows[-1]["error"] == {
        "category": "rate_limited",
        "http_status": 429,
        "attempts": 4,
        "retries": 3,
        "persistent_429": True,
        "rate_limit": {
            "limit": "tokens_per_day",
            "limit_value": 200000,
            "used": 199500,
            "requested": 4500,
            "retry_in_s": 123.5,
        },
    }
    assert rows[-1]["pacing"]["requests"] == 4
    assert f"Stopped: persistent {DIAGNOSTICS}" in out.err
    assert "groq_rate_limit" in out.err  # the provider's header log ran, masked
    assert "remaining_tokens=0" in out.err or '"remaining_tokens": "0"' in out.err
