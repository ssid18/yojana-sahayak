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
from types import SimpleNamespace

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


def test_retrieval_flags_choose_the_variant_and_are_fingerprinted(
    env: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[tuple[str, bool]] = []

    def capture(fake: FakeRetriever):  # noqa: ANN202
        def make(settings, _indexed, _stack):  # noqa: ANN001, ANN202
            seen.append((settings.retrieval_mode, settings.retrieval_rerank))
            return fake

        return make

    argv = ["--retrieval-only", "--file", str(env["dev"]), "--out", str(env["out"])]
    flags = ["--retrieval-mode", "hybrid", "--rerank"]
    with pytest.raises(RuntimeError, match="boom"):
        runner.main([*argv, *flags], retriever_factory=capture(FakeRetriever(fail_at=5)))
    assert seen == [("hybrid", True)]
    (run_dir,) = run_dirs(env["out"])
    run = read(run_dir)[0]
    fp = run["fingerprint"]
    assert (fp["settings"]["retrieval_mode"], fp["settings"]["retrieval_rerank"]) == (
        "hybrid",
        True,
    )
    assert fp["reranker"] == {
        "reranker_model": "BAAI/bge-reranker-v2-m3",
        "reranker_revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        "reranker_max_length": 1024,
    }
    assert set(run["settings"]) == {*runner.RECORDED_SETTINGS, *runner.RECORDED_RERANKER_SETTINGS}

    resume = ["--resume", run_dir.name, "--file", str(env["dev"]), "--out", str(env["out"])]
    assert runner.main(resume, retriever_factory=never_retrieve) == 1  # flags left out
    err = capsys.readouterr().err
    assert "settings.retrieval_mode" in err and "settings.retrieval_rerank" in err
    assert runner.main([*resume, *flags], retriever_factory=capture(FakeRetriever())) == 0
    assert read(run_dir)[0]["status"] == "complete"


def test_a_dense_run_records_no_reranker(env: dict) -> None:
    assert start(env, FakeRetriever()) == 0
    (run_dir,) = run_dirs(env["out"])
    run, rows, _ = read(run_dir)
    assert "reranker" not in run["fingerprint"]
    assert run["fingerprint"]["settings"]["retrieval_mode"] == "dense"
    assert not any("rerank" in r for r in rows)


def test_reranking_details_are_recorded_per_record() -> None:
    from app.retrieval.dense import RerankInfo

    record = SimpleNamespace(
        id="d001",
        question="q",
        status="ready",
        expected_behaviour="answer",
        language="en",
        script="Latn",
        categories=[],
        expected_schemes=["pmay_u"],
        gold_mode="any",
        gold_chunk_ids=["u01"],
    )
    scope = Scope(mode="unscoped", schemes=sorted(DOCS), per_scheme=True)
    chunks = [RetrievedChunk(payload=payload("u01", "pmay_u"), score=1.0)]
    info = RerankInfo(candidates=60, truncated=["u07"])
    pipeline = Retrieval(
        scope=scope, chunks=chunks, queried=sorted(DOCS), hits_per_scheme={}, rerank=info
    )
    row = runner.retrieval_row(record, pipeline, pipeline)
    assert row["rerank"] == {"candidates": 60, "truncated": ["u07"]}
    assert list(row)[-2:] == ["rerank", "completed_at"]


def test_retrieval_flags_do_not_apply_to_summarize(env: dict) -> None:
    argv = ["--summarize", "20260101T000000Z_dev_retrieval", "--rerank", "--out", str(env["out"])]
    with pytest.raises(SystemExit):
        runner.main(argv)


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


# ---------------------------------------------------------------- line endings in the fingerprint

FICTIONAL_SOURCES = {
    "app/main.py": "def main() -> None:\n    return None\n",
    "app/prompts/answer_v9.md": "# Prompt\n\nAnswer only from the passages.\n",
    "eval/runner.py": "X = 1\nY = 2\n",
    "eval/SCORING.md": "Rules\n- one\n- two\n",
    "ingestion/chunk/split.py": "def split(t: str) -> list[str]:\n    return t.split()\n",
    "ingestion/README.md": "Ingestion\n",
}


def to_crlf(path: Path) -> None:
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))


@pytest.fixture
def code_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The fingerprint pointed at a fictional repository root (the real files are never
    touched)."""
    root = tmp_path / "repo"
    monkeypatch.setattr(runner, "PROJECT_ROOT", root)
    monkeypatch.setattr(runner, "REPORTS_DIR", root / "eval" / "reports")
    return root


def fictional_sources(root: Path) -> list[Path]:
    """Files in every code directory, with both suffixes, some nested."""
    paths = []
    for rel, text in FICTIONAL_SOURCES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())
        paths.append(path)
    return paths


def test_the_same_source_with_crlf_or_lf_line_endings_has_the_same_code_hash(
    code_root: Path,
) -> None:
    paths = fictional_sources(code_root)
    lf = runner.code_fingerprint()
    for path in paths:  # each included file on its own
        to_crlf(path)
        assert b"\r\n" in path.read_bytes()
        assert runner.code_fingerprint() == lf, path
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    for path in paths:  # and every file at once
        to_crlf(path)
    assert runner.code_fingerprint() == lf


def test_a_real_source_change_still_changes_the_code_hash(code_root: Path) -> None:
    paths = fictional_sources(code_root)
    lf = runner.code_fingerprint()
    for path in paths:
        saved = path.read_bytes()
        for changed in (
            saved + b"Z = 3\n",  # an added line
            saved.replace(b"\n", b"\n\n", 1),  # an added blank line
            saved.replace(b"\n", b" \n", 1),  # trailing whitespace
            saved.replace(b"\n", b"\r", 1),  # a lone CR is content, not a line ending
            saved.replace(b"\n", b"\r\n") + b"#",  # CRLF plus a real change
        ):
            path.write_bytes(changed)
            assert runner.code_fingerprint() != lf, (path, changed)
        path.write_bytes(saved)
    assert runner.code_fingerprint() == lf
    (code_root / "eval" / "new_module.py").write_bytes(b"")
    assert runner.code_fingerprint() != lf


def test_every_source_file_in_the_real_fingerprint_is_normalized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A CRLF copy of every .py/.md file under the code directories hashes like the
    working tree (the copy is filtered by the fingerprint itself, so the run folders under
    eval/reports stay out exactly as they do for a real run)."""
    real = runner.code_fingerprint()
    root = tmp_path / "copy"
    converted = set()
    for top in runner.CODE_DIRS:
        for path in sorted((PROJECT_ROOT / top).rglob("*")):
            if path.is_file() and path.suffix in runner.CODE_SUFFIXES:
                rel = path.relative_to(PROJECT_ROOT)
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                data = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
                target.write_bytes(data)
                if b"\r\n" in data:  # empty files (package markers) have no line endings
                    converted.add(rel.as_posix())
    assert {  # every code directory and both suffixes really went through as CRLF
        "app/llm/provider.py",
        "app/rag/answer.py",
        "app/prompts/answer_v2.md",
        "eval/run_eval.py",
        "eval/SCORING.md",
        "ingestion/chunk.py",
    } <= converted
    monkeypatch.setattr(runner, "PROJECT_ROOT", root)
    monkeypatch.setattr(runner, "REPORTS_DIR", root / "eval" / "reports")
    assert runner.code_fingerprint() == real


def test_the_prompt_hash_ignores_crlf_line_endings_but_not_real_changes(
    env: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.rag.answer as answer

    settings = env["settings"]
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    prompt = prompts / f"{settings.llm_prompt_version}.md"
    prompt.write_bytes(FICTIONAL_SOURCES["app/prompts/answer_v9.md"].encode())
    monkeypatch.setattr(answer, "PROMPT_DIR", prompts)
    lf = runner.llm_fingerprint(settings)["prompt_sha256"]
    assert lf == hashlib.sha256(prompt.read_bytes()).hexdigest()  # LF files hash as before
    to_crlf(prompt)
    assert runner.llm_fingerprint(settings)["prompt_sha256"] == lf
    prompt.write_bytes(b"# Prompt\r\n\r\nAnswer from the passages.\r\n")
    assert runner.llm_fingerprint(settings)["prompt_sha256"] != lf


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
    (d005). `script` maps a question to outputs used first: an Exception is raised, a
    string is returned as the model's content."""

    model = "fake-llm"

    def __init__(self, script=None, headers=None, on_call=None, text=None) -> None:  # noqa: ANN001
        self.script = {q: list(v) for q, v in (script or {}).items()}
        self.headers = headers or rate_headers()
        self.on_call = on_call
        self.text = text or "Members get a blue card."
        self.messages: list[list[dict]] = []
        self.closed = False

    def complete_json(self, messages: list[dict], schema: dict, name: str) -> LLMResponse:
        self.messages.append(messages)
        question = asked(messages)
        if self.on_call:
            self.on_call(question)
        queued = self.script.get(question)
        out = queued.pop(0) if queued else None
        if isinstance(out, Exception):
            raise out
        if isinstance(out, str):
            content = out
        elif question == RECORDS[4]["question"]:
            content = answer_json(abstain=True, reason="not in the passages")
        else:
            first = re.search(r"\[chunk_id: (\S+)\]", messages[1]["content"]).group(1)
            content = answer_json((self.text, True, [first]))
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


def backends(
    fake: FakeRetriever, llm: AnswerLLM, clock: Clock | None = None, today: date | None = None
) -> runner.Backends:
    clock = clock or Clock()
    return runner.Backends(
        retriever=factory(fake),
        llm=lambda _settings: llm,
        lookup=fake_lookup,
        clock=clock,
        sleep=clock.sleep,
        logging=lambda _settings: None,  # global logging is set up only where a test needs it
        today=(lambda: today) if today else date.today,
    )


def start_full(
    env: dict,
    fake: FakeRetriever,
    llm: AnswerLLM,
    *extra: str,
    clock=None,
    today=None,  # noqa: ANN001
) -> int:
    argv = ["--file", str(env["dev"]), "--out", str(env["out"]), *extra]
    return runner.main(argv, backends=backends(fake, llm, clock, today))


def resume_full(
    env: dict, run_dir: Path, fake: FakeRetriever, llm: AnswerLLM, today: date | None = None
) -> int:
    argv = ["--resume", run_dir.name, "--file", str(env["dev"]), "--out", str(env["out"])]
    return runner.main(argv, backends=backends(fake, llm, today=today))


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
        "requested 4100; retry in 30 s), up to 4 attempt(s) by retry policy"
    )  # this fake provider does not count attempts, so the field says it is the policy's
    assert [(r["id"], r["status"]) for r in rows] == [("d001", "answered"), ("d002", "error")]
    assert rows[1]["error"]["persistent_429"] and rows[1]["error"]["max_attempts_policy"] == 4
    assert "attempts" not in rows[1]["error"] and run["provider_try_again_at"] is None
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
    "retry in 123.5 s), 1 attempt(s)"
)
GROQ_HEADERS = {
    "x-ratelimit-limit-requests": "1000",
    "x-ratelimit-limit-tokens": "8000",
    "x-ratelimit-remaining-requests": "990",
    "x-ratelimit-remaining-tokens": "7900",
    "x-ratelimit-reset-requests": "2h",
    "x-ratelimit-reset-tokens": "1s",
}


def groq_429(request: httpx.Request, retry_after: str = "1", kind: str = "TPD") -> httpx.Response:
    """A Groq-style 429 whose body names the organisation, project, account and a key;
    the response headers are the documented rate-limit headers."""
    assert request.headers["authorization"] == f"Bearer {GROQ_KEY}"
    per = {"TPD": "tokens per day", "TPM": "tokens per minute"}[kind]
    limit = {"TPD": "Limit 200000, Used 199500", "TPM": "Limit 8000, Used 7900"}[kind]
    message = (
        f"Rate limit reached for model `openai/gpt-oss-120b` in organization `{ORG}` "
        f"project `{PROJECT}` account `{ACCOUNT}` (key {OTHER_KEY}) on {per} ({kind}): "
        f"{limit}, Requested 4500. Please try again in 2m3.5s."
    )
    body = {"error": {"message": message, "type": "tokens", "code": "rate_limit_exceeded"}}
    headers = {**GROQ_HEADERS, "retry-after": retry_after, "x-ratelimit-remaining-tokens": "0"}
    return httpx.Response(429, json=body, headers=headers)


def groq_answer(request: httpx.Request) -> httpx.Response:
    """A Groq-style 200 answering from the first passage in the request."""
    user = json.loads(request.content)["messages"][1]["content"]
    first = re.search(r"\[chunk_id: (\S+)\]", user).group(1)
    content = answer_json(("Members get a blue card.", True, [first]))
    body = {
        "model": "openai/gpt-oss-120b",
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 1500,
            "completion_tokens": 300,
            "completion_tokens_details": {"reasoning_tokens": 100},
        },
    }
    return httpx.Response(200, json=body, headers=GROQ_HEADERS)


def groq_backends(handler, slept: list[float]) -> runner.Backends:  # noqa: ANN001
    """The real GroqProvider with the eval's retry hook (as make_llm builds it), over an
    in-process transport; the provider's own sleeps are recorded, never taken."""
    from app.llm.provider import GroqProvider
    from eval.pacing import retry_allowed

    clock = Clock()

    def provider(s) -> GroqProvider:  # noqa: ANN001
        return GroqProvider(
            s,
            transport=httpx.MockTransport(handler),
            sleep=slept.append,
            should_retry=retry_allowed,
        )

    return runner.Backends(
        retriever=factory(FakeRetriever()),
        llm=provider,
        lookup=fake_lookup,
        clock=clock,
        sleep=clock.sleep,
        logging=lambda _settings: None,
    )


@pytest.fixture
def keyed(env: dict, monkeypatch: pytest.MonkeyPatch) -> dict:
    settings = env["settings"].model_copy(update={"groq_api_key": SecretStr(GROQ_KEY)})
    monkeypatch.setattr(runner, "get_settings", lambda: settings)
    return env


def test_make_llm_wires_the_daily_limit_hook(keyed: dict) -> None:
    from eval.pacing import retry_allowed

    provider = runner.make_llm(runner.get_settings())
    assert provider._should_retry is retry_allowed
    provider.close()


def test_a_daily_limit_429_stops_at_once_and_resume_works(
    keyed: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    slept: list[float] = []
    calls = {"n": 0}

    def tpd_then_ok(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return groq_429(request, retry_after="400") if calls["n"] == 2 else groq_answer(request)

    argv = ["--file", str(keyed["dev"]), "--out", str(keyed["out"])]
    assert runner.main(argv, backends=groq_backends(tpd_then_ok, slept)) == runner.EXIT_STOPPED
    assert slept == [] and calls["n"] == 2  # no retry, no sleep: d001 answered, d002 stopped
    (run_dir,) = run_dirs(keyed["out"])
    run, rows, _ = read(run_dir)
    assert run["status"] == "partial" and run["status_reason"] == f"daily limit: {DIAGNOSTICS}"
    assert run["provider_try_again_at"].endswith("+00:00")  # Groq's time, UTC
    assert [(r["id"], r["status"]) for r in rows] == [("d001", "answered"), ("d002", "error")]
    error = rows[1]["error"]
    assert (error["daily_limit"], error["daily_limit_basis"], error["attempts"]) == (
        True,
        "tokens_per_day",
        1,
    )
    err = capsys.readouterr().err
    assert runner.DAILY_STOP_MESSAGE in err and f"--resume {run_dir.name}" in err
    assert "Provider try-again time (Groq's, UTC; not a resume time)" in err

    resume = ["--resume", run_dir.name, "--file", str(keyed["dev"]), "--out", str(keyed["out"])]
    assert runner.main(resume, backends=groq_backends(groq_answer, slept)) == 0
    run, rows, _ = read(run_dir)
    assert run["status"] == "complete" and run["provider_try_again_at"] is None
    assert [r["id"] for r in rows if r["status"] != "error"] == IDS  # one answer per record
    assert slept == []


def test_the_summary_counts_every_attempt_across_a_daily_limit_stop_and_resume(
    keyed: dict,
) -> None:
    calls = {"n": 0}

    def tpd_then_ok(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return groq_429(request, retry_after="400") if calls["n"] == 2 else groq_answer(request)

    slept: list[float] = []
    out = ["--file", str(keyed["dev"]), "--out", str(keyed["out"])]
    assert runner.main(out, backends=groq_backends(tpd_then_ok, slept)) == runner.EXIT_STOPPED
    (run_dir,) = run_dirs(keyed["out"])
    resume = ["--resume", run_dir.name, *out]
    assert runner.main(resume, backends=groq_backends(groq_answer, slept)) == 0
    run, lines, summary = read(run_dir)
    latest = summary["answers"]["operational"]
    every = summary["answers"]["operational_all_attempts"]

    # d002's daily-limit line is superseded by its answer on resume
    assert every["lines"] == len(IDS) + 1 == len(lines)
    assert every["superseded"] == [{"line": 2, "id": "d002", "status": "error"}]
    assert (latest["http_429"], every["totals"]["http_429"]) == (0, 1)
    assert every["totals"]["requests"] == latest["requests"] + 1
    assert every["totals"]["calls"] == latest["llm_calls"] + 1  # the failed call
    # the line totals equal what run.json recorded per segment as the run went
    usage = [s["usage"] for s in run["segments"]]
    assert len(usage) == 2 and every["segments"]["compared"] and every["segments"]["all_match"]
    for field in ("calls", "requests", "prompt_tokens", "completion_tokens", "http_429"):
        assert every["totals"][field] == sum(u[field] for u in usage)

    md = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "### All attempts (every results line, including lines superseded on resume)" in md
    assert "superseded on resume: line 2 d002 (error)" in md
    assert "Against run.json segment usage (2 segment(s)): matches on every field." in md
    assert "### Latest line per record (the answers above)" in md

    # --summarize rebuilds the same bytes and leaves the run's own files alone
    kept = ("results.jsonl", "run.json", "spot_check.json")
    rebuilt = ("summary.json", "summary.md")
    before = {name: (run_dir / name).read_bytes() for name in kept + rebuilt}
    summarize = ["--summarize", run_dir.name, "--out", str(keyed["out"])]
    for _ in range(2):
        assert runner.main(summarize, retriever_factory=never_retrieve) == 0
        assert {name: (run_dir / name).read_bytes() for name in kept + rebuilt} == before


def test_without_a_resume_both_operational_views_agree(env: dict) -> None:
    assert start_full(env, FakeRetriever(), AnswerLLM()) == 0
    _, lines, summary = read(run_dirs(env["out"])[0])
    latest = summary["answers"]["operational"]
    every = summary["answers"]["operational_all_attempts"]
    assert every["lines"] == len(lines) and every["superseded"] == []
    assert every["totals"]["requests"] == latest["requests"]
    assert every["totals"]["http_429"] == latest["http_429"]
    assert every["totals"]["transport_retries"] == latest["transport_retries"]
    assert every["totals"]["pacing_wait_s"] == latest["pacing_wait_s"]
    assert every["segments"]["all_match"]


def test_a_429_that_succeeds_on_retry_is_counted_from_the_providers_own_events(
    keyed: dict,
) -> None:
    slept: list[float] = []
    sent = {"n": 0}

    def once_429(request: httpx.Request) -> httpx.Response:
        sent["n"] += 1
        if sent["n"] == 1:  # per-minute: retried after retry-after
            return groq_429(request, retry_after="2", kind="TPM")
        return groq_answer(request)

    argv = ["--file", str(keyed["dev"]), "--out", str(keyed["out"]), "--ids", "d001"]
    assert runner.main(argv, backends=groq_backends(once_429, slept)) == 0
    assert slept == [2.0]
    _, (row,), summary = read(run_dirs(keyed["out"])[0])
    assert row["status"] == "answered"
    assert row["answer"]["attempts"][0]["transport_retries"] == 1
    assert row["provisional"]["integrity"]["http_429"] == 1
    (call,) = row["pacing"]["calls"]
    assert (call["attempts"], call["transport_retries"], call["requests"]) == (2, 1, 2)
    assert call["http_statuses"] == ["429", "200"]
    op = summary["answers"]["operational"]
    assert (op["http_429"], op["transport_retries"], op["requests"]) == (1, 1, 2)


def test_a_persistent_per_minute_429_counts_every_real_attempt(keyed: dict) -> None:
    slept: list[float] = []
    argv = ["--file", str(keyed["dev"]), "--out", str(keyed["out"]), "--ids", "d001"]
    handler = lambda r: groq_429(r, retry_after="2", kind="TPM")  # noqa: E731
    assert runner.main(argv, backends=groq_backends(handler, slept)) == runner.EXIT_STOPPED
    assert slept == [2.0, 2.0, 2.0]
    run, (row,), summary = read(run_dirs(keyed["out"])[0])
    assert run["status_reason"].startswith("persistent HTTP 429 rate limited (tokens per minute")
    assert run["status_reason"].endswith("4 attempt(s)")
    assert (row["error"]["attempts"], row["error"]["http_statuses"]) == (4, ["429"] * 4)
    assert summary["answers"]["operational"]["http_429"] == 4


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
    from eval.pacing import retry_allowed

    settings = env["settings"].model_copy(update={"groq_api_key": SecretStr(GROQ_KEY)})
    monkeypatch.setattr(runner, "get_settings", lambda: settings)

    def provider(s) -> GroqProvider:  # noqa: ANN001  (as make_llm builds it)
        return GroqProvider(
            s,
            transport=httpx.MockTransport(groq_429),
            sleep=lambda _s: None,
            should_retry=retry_allowed,
        )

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
    assert run["status_reason"] == f"daily limit: {DIAGNOSTICS}"
    assert summary["status_reason"] == run["status_reason"]
    assert [(r["id"], r["status"]) for r in rows] == [("d001", "error"), ("d001", "error")]
    assert rows[-1]["answer"]["error"] == DIAGNOSTICS
    assert rows[-1]["error"] == {
        "category": "rate_limited",
        "http_status": 429,
        "attempts": 1,
        "retries": 0,
        "http_statuses": ["429"],
        "daily_limit": True,
        "persistent_429": False,
        "rate_limit": {
            "limit": "tokens_per_day",
            "limit_value": 200000,
            "used": 199500,
            "requested": 4500,
            "retry_in_s": 123.5,
            "retry_after_s": 1.0,
        },
        "daily_limit_basis": "tokens_per_day",
    }
    assert rows[-1]["pacing"]["requests"] == 1
    assert runner.DAILY_STOP_MESSAGE in out.err and f"Detail: {DIAGNOSTICS}" in out.err
    assert set(run["redaction"]) >= {"results.jsonl", "summary.json", "summary.md", "console"}
    assert "groq_rate_limit" in out.err  # the provider's header log ran, masked
    assert "remaining_tokens=0" in out.err or '"remaining_tokens": "0"' in out.err


# ---------------------------------------------------------------- segments and `today`


def test_a_resume_on_a_later_day_keeps_the_runs_today_and_fingerprint(env: dict) -> None:
    with pytest.raises(RuntimeError, match="boom"):
        start_full(env, FakeRetriever(fail_at=5), AnswerLLM(), today=date(2026, 11, 7))
    (run_dir,) = run_dirs(env["out"])
    again = AnswerLLM()
    assert resume_full(env, run_dir, FakeRetriever(), again, today=date(2026, 11, 8)) == 0
    assert all("Today's date is 2026-11-07." in m[0]["content"] for m in again.messages)
    run, rows, _ = read(run_dir)
    assert run["today"] == "2026-11-07" and "today" not in run["fingerprint"]
    first, second = run["segments"]
    for segment in (first, second):  # every segment keeps the run's own values
        assert segment["today"] == "2026-11-07"
        assert segment["fingerprint_sha256"] == run["fingerprint_sha256"]
        assert set(segment) >= {"started_at", "ended_at", "commit", "lines_written", "usage"}
    assert (first["status"], first["status_reason"]) == ("partial", "error: RuntimeError")
    assert first["lines_written"] == 2 and first["usage"]["calls"] == 2  # d001, d002
    assert (second["status"], second["lines_written"]) == ("complete", 6)
    assert second["usage"]["calls"] == 6 and second["usage"]["requests"] == 6
    assert len(rows) == 8


def test_a_resume_is_refused_when_the_runs_today_is_missing(
    env: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(RuntimeError):
        start_full(env, FakeRetriever(fail_at=5), AnswerLLM())
    (run_dir,) = run_dirs(env["out"])
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    del run["today"]
    (run_dir / "run.json").write_text(json.dumps(run), encoding="utf-8")
    before = (run_dir / "run.json").read_bytes()
    assert resume_full(env, run_dir, FakeRetriever(), AnswerLLM()) == 1
    assert "no valid `today`" in capsys.readouterr().err
    assert (run_dir / "run.json").read_bytes() == before  # nothing written, no new segment


# ---------------------------------------------------------------- redaction counts, labels


def test_run_json_counts_masks_per_file_and_never_the_values(env: dict) -> None:
    from eval.redaction import RULE_NAMES

    assert start_full(env, FakeRetriever(), AnswerLLM(), "--ids", "d001") == 0
    run = read(run_dirs(env["out"])[0])[0]
    zero = dict.fromkeys(RULE_NAMES, 0)
    assert run["redaction"]["results.jsonl"] == zero and run["redaction"]["console"] == zero
    assert "run.json" not in run["redaction"]  # a file cannot count itself

    fake_id = "org_01fictional9xyz"
    llm = AnswerLLM(text=f"Write to {fake_id} for help.")
    assert start_full(env, FakeRetriever(), llm, "--ids", "d001,d002") == 0
    run_dir = run_dirs(env["out"])[-1]
    run = read(run_dir)[0]
    assert run["redaction"]["results.jsonl"]["account_id"] == 2  # one per answer
    for path in run_dir.iterdir():
        assert fake_id not in path.read_text(encoding="utf-8"), path.name


def test_summaries_label_answers_provisional_and_report_the_new_diagnostics(env: dict) -> None:
    assert start_full(env, FakeRetriever(), AnswerLLM()) == 0
    run_dir = run_dirs(env["out"])[0]
    summary = read(run_dir)[2]
    md = (run_dir / "summary.md").read_text(encoding="utf-8")
    label = summary["answers"]["label"]
    assert label.startswith("provisional (code-only)") and label[1:] in md  # same text
    assert "Sensitivity view, abstentions the model chose" in md
    assert "Forced abstentions by source: none" in md
    assert summary["answers"]["abstention"]["model_chosen_only"]["tp"] == 1  # d005
    assert summary["answers"]["operational"]["near_cap"] == {
        "threshold_tokens": 1639,
        "records": 0,
        "ids": [],
    }
    assert "Near the completion cap (an attempt used >= 1639 completion tokens" in md


# ---------------------------------------------------------------- discarded model output


OFF_TOPIC = "Aadhaar seeding happens at the bank."  # fictional


def test_discarded_model_output_is_kept_for_developers_only(env: dict) -> None:
    from eval.pacing import model_output

    q1, q2, q3 = (r["question"] for r in RECORDS[:3])
    not_factual = answer_json((OFF_TOPIC, False, []))  # forced abstention: no_factual
    invalid = answer_json(("Members get a red car.", True, ["fabricated"]))  # retried
    script = {q1: [not_factual], q2: [invalid]}
    assert (
        start_full(env, FakeRetriever(), AnswerLLM(script=script), "--ids", "d001,d002,d003") == 0
    )
    run_dir = run_dirs(env["out"])[0]
    _, rows, _ = read(run_dir)
    d001, d002, d003 = rows

    assert d001["status"] == "abstained" and d001["answer"]["abstain_source"] == "no_factual"
    assert d001["pacing"]["calls"][0]["discarded_model_output"] == model_output(not_factual)
    assert d001["answer"]["sentences"] == []  # the user saw only the abstain message

    assert d002["status"] == "answered" and d002["answer"]["retried"]
    first, second = d002["pacing"]["calls"]
    assert first["discarded_model_output"]["sentences"][0]["citations"] == ["fabricated"]
    assert "discarded_model_output" not in second  # what the user saw is the answer itself

    assert "discarded_model_output" not in d003["pacing"]["calls"][0]  # answered as given

    # Never in the answer, the summaries or the spot-check file.
    for row in rows:
        assert OFF_TOPIC not in json.dumps(row["answer"]) and "red car" not in json.dumps(
            row["answer"]
        )
    for name in ("summary.json", "summary.md", "spot_check.json"):
        text = (run_dir / name).read_text(encoding="utf-8")
        assert OFF_TOPIC not in text and "red car" not in text and "discarded" not in text


def test_discarded_model_output_is_redacted(env: dict) -> None:
    fake_id = "acct_7fictional3"
    q1 = RECORDS[0]["question"]
    script = {q1: [answer_json((f"Ask {fake_id}.", False, []))]}
    assert start_full(env, FakeRetriever(), AnswerLLM(script=script), "--ids", "d001") == 0
    run_dir = run_dirs(env["out"])[0]
    text = (run_dir / "results.jsonl").read_text(encoding="utf-8")
    assert fake_id not in text and "Ask [REDACTED-ID]." in text
    assert read(run_dir)[0]["redaction"]["results.jsonl"]["account_id"] == 1


def test_capturing_output_changes_no_answer() -> None:
    from app.rag.answer import answer_question
    from eval.pacing import Limits, PacedLLM, Pacer
    from tests.rag_fakes import FakeLLM, lookup_from, manifest
    from tests.rag_fakes import FakeRetriever as ChunkRetriever

    chunks = [payload("u1", "pmay_u"), payload("g1", "pmay_g")]
    scripts = [
        (answer_json(("Members get a blue card.", True, ["u1"])),),
        (answer_json((OFF_TOPIC, False, [])),),
        (
            answer_json(("Bad.", True, ["x"])),
            answer_json(("Members get a blue card.", True, ["u1"])),
        ),
        ("not json", "still not json"),
    ]

    def run(outputs: tuple, capture: bool) -> dict:
        clock = Clock()
        pacer = Pacer(Limits(), clock=clock, sleep=clock.sleep)
        llm = PacedLLM(FakeLLM(*outputs), pacer, max_retries=3, capture_outputs=capture)
        llm.start_record()
        result = answer_question(
            "Tell me about PMAY-U",
            retriever=ChunkRetriever(chunks),
            llm=llm,
            lookup=lookup_from(*chunks),
            manifest=manifest(),
            today=date(2026, 11, 7),
        )
        return result.model_dump(exclude={"timings_ms"})

    for outputs in scripts:
        assert run(outputs, capture=True) == run(outputs, capture=False)


def test_ask_output_never_shows_the_discarded_sentence() -> None:
    from app.rag.answer import answer_question
    from scripts.ask import render
    from tests.rag_fakes import FakeLLM, lookup_from, manifest
    from tests.rag_fakes import FakeRetriever as ChunkRetriever

    chunks = [payload("u1", "pmay_u")]
    result = answer_question(  # the ordinary answer path, as ask.py calls it
        "Tell me about PMAY-U",
        retriever=ChunkRetriever(chunks),
        llm=FakeLLM(answer_json((OFF_TOPIC, False, []))),
        lookup=lookup_from(*chunks),
        manifest=manifest(),
        today=date(2026, 11, 7),
    )
    assert result.status == "abstained" and result.abstain_source == "no_factual"
    for shown in (render(result), result.model_dump_json()):
        assert OFF_TOPIC not in shown and "discarded_model_output" not in shown
