"""Retrieval-only eval runner: artifacts, metrics, resume, summarize, secrets, test isolation.

A fictional data dir, made-up records and a fake ranked retriever stand in for the real
dataset, BGE-M3 and Qdrant. No model, index, API or real eval file is touched.
"""

import csv
import hashlib
import json
import re
from pathlib import Path

import pytest
from pydantic import SecretStr

import eval.dataset as dataset
import eval.run_eval as runner
from app.config import PROJECT_ROOT
from app.retrieval.dense import Retrieval, RetrievedChunk, Scope
from eval.dataset import ConfirmationRefused
from ingestion.sources import COLUMNS as SOURCE_COLUMNS
from tests.rag_fakes import payload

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
        ["--file", str(env["dev"])],  # full mode is not implemented yet
        ["--resume", "20261106T101500Z_dev_retrieval", "--ids", "d001"],
        ["--summarize", "../elsewhere"],
        ["--retrieval-only", "--limit", "0"],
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
