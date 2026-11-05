"""Gold-label helper: BM25, grep, neighbours, blind/ranked views, test-split safety, no writes.

Fictional chunks and records only; a fake dense search and a fake Qdrant client stand in
for BGE-M3 and Qdrant. Never touches the real eval files or the real index.
"""

import builtins
import csv
import hashlib
import io
import json
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import eval.dataset as dataset
import scripts.label_gold as lg
from app.config import PROJECT_ROOT
from eval.dataset import ConfirmationRefused, EvalQuestion
from ingestion.sources import COLUMNS as SOURCE_COLUMNS

DOCS = {"pm_kisan": "doc_kisan", "pmay_g": "doc_gramin", "pmay_u": "doc_urban"}


def chunk(chunk_id: str, scheme: str, index: int, text: str) -> dict:
    doc = DOCS[scheme]
    return {
        "chunk_id": chunk_id,
        "doc_id": doc,
        "scheme_id": scheme,
        "version": 1,
        "chunk_index": index,
        "page_start": index + 1,
        "page_end": index + 1,
        "section": f"Test section {index}",
        "context_header": f"Scheme: Test {scheme} | Document: Test {doc} | Section: Test section {index}",
        "text": text,
        "document_title": f"Test {doc}",
    }


CHUNKS = {
    c["chunk_id"]: c
    for c in [
        chunk("k0", "pm_kisan", 0, "Test Scheme Gamma pays members in three parts."),
        chunk("k1", "pm_kisan", 1, "Payments under Test Scheme Gamma reach a bank account."),
        chunk("g0", "pmay_g", 0, "Test Scheme Beta lists three checks for each household."),
        chunk("g1", "pmay_g", 1, "A household with a red car is removed from Test Scheme Beta."),
        chunk("u0", "pmay_u", 0, "Test Scheme Alpha gives each member a blue card."),
        chunk("u1", "pmay_u", 1, "The blue card of Test Scheme Alpha closes on Friday."),
        chunk("u2", "pmay_u", 2, "Members of Test Scheme Alpha meet in the hall."),
    ]
}
DOC_ORDER = ["k0", "k1", "g0", "g1", "u0", "u1", "u2"]  # scheme, doc, chunk_index
DENSE = {
    "pmay_u": [("u1", 0.91), ("u0", 0.83), ("u2", 0.55)],
    "pmay_g": [("g1", 0.42)],
    "pm_kisan": [("k1", 0.40)],
}
SCORE = re.compile(r"\d+\.\d{2,}")


def dense_factory(results: dict | None = None, calls: list | None = None):  # noqa: ANN201
    results = DENSE if results is None else results

    def factory():  # noqa: ANN202
        if calls is not None:
            calls.append("loaded")

        def search(question: str, schemes: list[str], k: int) -> dict:
            return {s: hits[:k] for s, hits in results.items() if s in schemes}

        return search

    return factory


def no_dense():  # noqa: ANN201
    raise AssertionError("dense search must not be loaded")


def record(rid: str = "d001", **overrides) -> EvalQuestion:  # noqa: ANN003
    data = {
        "id": rid,
        "question": "What colour is the Test Scheme Alpha blue card?",
        "language": "en",
        "script": "Latn",
        "expected_schemes": ["pmay_u"],
        "categories": ["single_fact"],
        "expected_behaviour": "answer",
        "expected_key_facts": ["The card is blue"],
        "must_not_contain": [],
        "expected_source_docs": ["doc_urban"],
        "gold_chunk_ids": [],
        "needs_verification": False,
        "notes": "",
        "status": "ready",
        "gold_mode": None,
    }
    return EvalQuestion.model_validate(data | overrides)


def helper(**kw) -> lg.Helper:  # noqa: ANN003
    kw.setdefault("dense_factory", dense_factory())
    return lg.Helper(dict(CHUNKS), **kw)


def ids_in(text: str) -> list[str]:
    """Candidate chunk_ids in output order (lines that start a candidate)."""
    return re.findall(r"^\s{4}([a-z][0-9])\b", text, flags=re.M)


def assert_blind(text: str) -> None:
    low = text.lower()
    for word in ("dense", "bm25", "score", "rank", "#"):
        assert word not in low, word
    assert not SCORE.search(text), SCORE.search(text)


# ---------------------------------------------------------------- BM25


def test_tokenize_lowercases_and_keeps_devanagari_words_whole() -> None:
    assert lg.tokenize("किसान सम्मान, PM-KISAN pmay_u।") == [
        "किसान",
        "सम्मान",
        "pm",
        "kisan",
        "pmay_u",
    ]


def test_bm25_matches_the_okapi_formula() -> None:
    bm25 = lg.BM25(CHUNKS.values())
    docs = [lg.tokenize(lg.searchable(CHUNKS[c])) for c in DOC_ORDER]
    avg = sum(map(len, docs)) / len(docs)

    def expected(chunk_id: str, query: str) -> float:
        tokens = docs[DOC_ORDER.index(chunk_id)]
        total = 0.0
        for term in set(lg.tokenize(query)):
            df = sum(term in d for d in docs)
            idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
            f = tokens.count(term)
            total += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * len(tokens) / avg)) if f else 0.0
        return total

    scores = bm25.score("blue card friday")
    assert set(scores) == {"u0", "u1"}
    for chunk_id in ("u0", "u1"):
        assert scores[chunk_id] == pytest.approx(expected(chunk_id, "blue card friday"))
    assert scores["u1"] > scores["u0"]  # the rare term "friday" only appears in u1
    assert (lg.K1, lg.B) == (1.2, 0.75)


def test_bm25_prefers_shorter_chunks_for_the_same_term_count() -> None:
    short = chunk("u0", "pmay_u", 0, "zeta card")
    long = chunk("u1", "pmay_u", 1, "zeta card with many more words added to make it long")
    scores = lg.BM25([short, long]).score("zeta")
    assert scores["u0"] > scores["u1"] > 0


def test_bm25_search_is_top_k_per_scheme_and_ties_keep_document_order() -> None:
    same = [chunk(f"u{i}", "pmay_u", i, "identical text about a blue card") for i in (2, 0, 1)]
    other = [chunk("g0", "pmay_g", 0, "a blue card here as well")]
    results = lg.BM25(same + other).search("blue card", k=2)
    assert [c for c, _ in results["pmay_u"]] == ["u0", "u1"]
    assert [c for c, _ in results["pmay_g"]] == ["g0"]


def test_bm25_returns_nothing_without_shared_terms() -> None:
    bm25 = lg.BM25(CHUNKS.values())
    assert bm25.search("zzz", k=15) == {}
    assert bm25.search("किसान", k=15) == {}  # Devanagari query, English chunks


# ---------------------------------------------------------------- grep and show


def test_grep_is_case_insensitive_in_document_order_and_capped() -> None:
    text = "\n".join(helper().grep("TEST SCHEME"))
    assert re.findall(r"^  ([a-z][0-9]) ·", text, flags=re.M) == DOC_ORDER
    capped = "\n".join(helper(max_matches=2).grep("blue card"))
    assert "2 chunk(s)" in capped and "showing the first" not in capped
    capped = "\n".join(helper(max_matches=1).grep("blue card"))
    assert "showing the first 1" in capped
    assert helper().grep("(")[0].startswith("Invalid regex")


def test_show_lists_neighbours_within_the_same_document() -> None:
    def shown(lines: list[str]) -> list[str]:
        return re.findall(r"^(>>|  ) ([a-z][0-9]) ·", "\n".join(lines), flags=re.M)

    h = helper(dense_factory=no_dense)
    assert shown(h.show(["u1"])) == [("  ", "u0"), (">>", "u1"), ("  ", "u2")]
    assert shown(h.show(["u0"], 1)) == [(">>", "u0"), ("  ", "u1")]
    assert shown(h.show(["u2"], 5)) == [("  ", "u0"), ("  ", "u1"), (">>", "u2")]
    assert shown(h.show(["u1"], 0)) == [(">>", "u1")]
    assert "Context header: Scheme: Test pmay_u" in "\n".join(h.show(["u1"]))
    assert h.show(["nope"]) == ["Unknown chunk_id nope: not in the current chunk files"]


# ---------------------------------------------------------------- dense and merge


class FakeClient:
    def __init__(self, hits: dict) -> None:
        self.hits, self.calls = hits, []

    def query_points(self, collection: str, **kw):  # noqa: ANN003, ANN201
        self.calls.append((collection, kw))
        scheme = kw["query_filter"].must[1].match.value
        points = [
            SimpleNamespace(payload={"chunk_id": c}, score=s) for c, s in self.hits.get(scheme, [])
        ]
        return SimpleNamespace(points=points[: kw["limit"]])


def test_dense_search_sends_one_filtered_query_per_scheme() -> None:
    client = FakeClient(DENSE)
    out = lg.dense_search(client, "scheme_chunks", [0.1, 0.2], ["pmay_g", "pmay_u"], 2)
    assert out == {"pmay_g": [("g1", 0.42)], "pmay_u": [("u1", 0.91), ("u0", 0.83)]}
    assert len(client.calls) == 2
    for (collection, kw), scheme in zip(client.calls, ["pmay_g", "pmay_u"], strict=True):
        assert collection == "scheme_chunks" and kw["using"] == "dense" and kw["limit"] == 2
        assert kw["query"] == [0.1, 0.2] and kw["with_payload"] == ["chunk_id"]
        conditions = {(c.key, c.match.value) for c in kw["query_filter"].must}
        assert conditions == {("is_current", True), ("scheme_id", scheme)}


def test_merge_unions_results_and_reports_ids_missing_from_the_chunk_files() -> None:
    found, missing = lg.merge(
        CHUNKS, {"pmay_u": [("u1", 0.9), ("zz", 0.8)]}, {"pmay_u": [("u1", 3.0), ("u0", 1.0)]}
    )
    by_id = {c.chunk["chunk_id"]: c for c in found}
    assert set(by_id) == {"u0", "u1"} and missing == ["zz"]
    assert by_id["u1"].dense == (1, 0.9) and by_id["u1"].bm25 == (1, 3.0)
    assert by_id["u0"].dense is None and by_id["u0"].bm25 == (2, 1.0)


# ---------------------------------------------------------------- views


def test_default_dev_view_is_blind_and_in_document_order() -> None:
    gold = record(gold_chunk_ids=["u0"], gold_mode="any")
    text = "\n".join(helper(records={"d001": gold}).record("d001"))
    # Dense finds k1, g1, u0-u2; BM25 adds k0 and g0 ("test", "scheme" are in every chunk).
    assert ids_in(text) == DOC_ORDER
    assert "Candidates: 7, in document order" in text and "u0 [gold]" in text
    assert_blind(text)


def test_blind_view_is_the_same_whatever_the_retrieval_order_or_scores() -> None:
    shuffled = {
        "pmay_u": [("u2", 0.99), ("u1", 0.10), ("u0", 0.50)],
        "pmay_g": [("g1", 0.01)],
        "pm_kisan": [("k1", 0.77)],
    }
    a = helper().ask("Which card do members of Test Scheme Alpha get?")
    b = helper(dense_factory=dense_factory(shuffled)).ask(
        "Which card do members of Test Scheme Alpha get?"
    )
    assert a == b


def test_ranked_dev_view_shows_ranks_scores_and_retrievers() -> None:
    text = "\n".join(helper(ranked=True).ask("blue card friday"))
    assert "ranked within each scheme (--ranked)" in text
    assert "u1 · dense #1 0.910 · bm25 #1" in text
    assert "u0 · dense #2 0.830 · bm25 #2" in text
    assert "u2 · dense #3 0.550" in text and "u2 · dense #3 0.550 · bm25" not in text
    assert ids_in(text) == ["k1", "g1", "u1", "u0", "u2"]  # best rank first within each scheme


def test_ranked_view_is_refused_for_the_test_split() -> None:
    with pytest.raises(ValueError, match="dev only"):
        helper(split="test", ranked=True)


def test_test_view_and_its_diagnostics_are_score_free() -> None:
    results = DENSE | {"pmay_u": [("u1", 0.91), ("zz", 0.90), ("u0", 0.83)]}
    h = helper(split="test", records={"t001": record("t001")}, dense_factory=dense_factory(results))
    text = "\n".join(h.record("t001") + h.ask("blue card") + h.keyword("blue card"))
    text += "\n".join(h.grep("card") + h.show(["u1"]))
    assert "Note: 1 retrieved chunk_id(s) are not in the current chunk files" in text
    assert_blind(text)
    assert ids_in("\n".join(h.ask("blue card"))) == ["k1", "g1", "u0", "u1"]


def test_gold_marker_reflects_existing_labels_only() -> None:
    labelled = record(gold_chunk_ids=["u2", "gone"], gold_mode="all")
    h = helper(records={"d001": labelled, "d002": record("d002")})
    text = "\n".join(h.record("d001"))
    assert text.count("[gold]") == 1 and "u2 [gold]" in text
    assert "gone · not in the current chunk files" in text
    assert "Existing gold labels (gold_mode all):" in text
    assert "[gold]" not in "\n".join(h.record("d002") + h.ask("blue card") + h.keyword("blue card"))
    assert "Existing gold labels (gold_mode null): none" in "\n".join(h.record("d002"))
    assert h.record("d999")[0].startswith("No record d999")


def test_dense_search_is_loaded_lazily_and_once() -> None:
    h = helper(dense_factory=no_dense)
    h.grep("card"), h.show(["u0"]), h.keyword("card")  # none of these need dense search
    calls: list[str] = []
    h = helper(dense_factory=dense_factory(calls=calls))
    h.ask("one"), h.ask("two")
    assert calls == ["loaded"]


@pytest.mark.parametrize("split", ["dev", "test"])
def test_interactive_session(split: str) -> None:
    rid = "d001" if split == "dev" else "t001"
    inputs = iter(
        [
            rid,
            "ask blue card",
            "keyword card",
            "grep friday",
            "show u1 0",
            "help",
            "nonsense",
            "quit",
        ]
    )
    written: list[str] = []
    h = helper(split=split, records={rid: record(rid)})
    h.interactive(read=lambda _prompt: next(inputs), write=written.append)
    text = "\n".join(written)
    assert written[0] == lg.HELP and "Unknown command: 'nonsense'" in text
    assert f"{rid} · en/Latn" in text and "Keyword search for: card" in text
    assert "grep /friday/" in text and ">> u1 ·" in text
    assert_blind(text)  # dev is blind by default too
    with pytest.raises(StopIteration):
        next(inputs)  # stopped at "quit"
    ended: list[str] = []
    h.interactive(read=lambda _p: (_ for _ in ()).throw(EOFError), write=ended.append)
    assert ended == [lg.HELP]


# ---------------------------------------------------------------- CLI (fake data dir)


def write_jsonl(path: Path, *records: EvalQuestion) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(r.model_dump_json() + "\n" for r in records), encoding="utf-8")
    return path


@pytest.fixture
def data(settings, monkeypatch: pytest.MonkeyPatch):  # noqa: ANN001, ANN201
    """A fictional data dir: manifest, chunk files and sources.csv; no model, no Qdrant."""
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
        path.write_text(
            json.dumps([c for c in CHUNKS.values() if c["doc_id"] == doc]), encoding="utf-8"
        )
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
    monkeypatch.setattr(lg, "get_settings", lambda: settings)
    monkeypatch.setattr(lg, "make_dense", lambda _settings, _stack: dense_factory()())
    return settings


def snapshot(*roots: Path) -> dict:
    return {
        p: (p.stat().st_size, p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
        for root in roots
        for p in sorted(root.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }


def forbid_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    real_open = io.open

    def guarded(file, mode="r", *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        if any(flag in mode for flag in "wax+"):
            raise AssertionError(f"write attempted: {file} ({mode})")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(io, "open", guarded)
    monkeypatch.setattr(builtins, "open", guarded)


def test_cli_runs_every_command_and_writes_nothing(
    data,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],  # noqa: ANN001
) -> None:
    dev = write_jsonl(
        tmp_path / "sets" / "dev.jsonl", record(gold_chunk_ids=["u0"], gold_mode="any")
    )
    before = snapshot(tmp_path, PROJECT_ROOT / "eval")
    forbid_writes(monkeypatch)
    inputs = iter(["d001", "quit"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(inputs))
    runs = [
        ["--file", str(dev), "--id", "d001"],
        ["--question", "blue card"],
        ["--grep", "card"],
        ["--show", "u1", "--context", "2"],
        ["--file", str(dev), "-i"],
    ]
    for argv in runs:
        assert lg.main(argv) == 0, argv
    blind = capsys.readouterr().out
    assert "Dataset: " in blind and "1 record(s) loaded" in blind and "u0 [gold]" in blind
    assert_blind(blind)
    assert lg.main(["--file", str(dev), "--id", "d001", "--ranked"]) == 0
    assert "dense #1" in capsys.readouterr().out
    assert snapshot(tmp_path, PROJECT_ROOT / "eval") == before


def test_cli_test_split_confirms_before_reading_the_file(
    data,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],  # noqa: ANN001
) -> None:
    held = write_jsonl(tmp_path / "held" / "t.jsonl", record("t001"))
    events: list = []
    real_read_bytes, real_settings = Path.read_bytes, lg.get_settings

    def read_bytes(self: Path) -> bytes:
        events.append(("read", self.name))
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    monkeypatch.setattr(lg, "get_settings", lambda: events.append("settings") or real_settings())

    def refuse() -> None:
        events.append("confirm")
        raise ConfirmationRefused("not confirmed")

    monkeypatch.setattr(dataset, "confirm_test_split", refuse)
    assert lg.main(["--split", "test", "--file", str(held), "--id", "t001"]) == 2
    assert events == ["confirm"]  # nothing loaded or read after a refusal

    events.clear()
    monkeypatch.setattr(dataset, "confirm_test_split", lambda: events.append("confirm"))
    assert lg.main(["--split", "test", "--file", str(held), "--id", "t001"]) == 0
    assert events[0] == "confirm" and ("read", "t.jsonl") in events
    out = capsys.readouterr().out
    assert "t001 · en/Latn" in out
    assert_blind(out)

    events.clear()
    assert lg.main(["--split", "test", "--file", str(held), "--grep", "card"]) == 0
    assert events[0] == "confirm" and ("read", "t.jsonl") not in events  # grep reads no dataset


def test_cli_test_split_refuses_without_a_terminal(
    data,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,  # noqa: ANN001
) -> None:
    held = write_jsonl(tmp_path / "held" / "t.jsonl", record("t001"))
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr(builtins, "input", lambda _p="": pytest.fail("must not prompt"))
    assert lg.main(["--split", "test", "--file", str(held), "--id", "t001"]) == 2


def test_cli_test_split_path_rules_and_ranked_refusal(
    data,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,  # noqa: ANN001
) -> None:
    monkeypatch.setattr(
        dataset, "confirm_test_split", lambda: pytest.fail("must not get as far as confirming")
    )
    outside = tmp_path / "held" / "t.jsonl"  # never created: refused before any access
    for argv in (
        ["--split", "test", "--grep", "card"],  # no --file
        [
            "--split",
            "test",
            "--file",
            str(PROJECT_ROOT / "eval" / "held_out.jsonl"),
            "--grep",
            "card",
        ],
        ["--split", "test", "--file", "eval/held_out.jsonl", "--grep", "card"],
        ["--split", "test", "--file", str(outside), "--ranked", "--grep", "card"],
    ):
        with pytest.raises(SystemExit):
            lg.main(argv)


def test_progress_bars_are_dropped_and_other_stderr_is_kept(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with lg.quiet_progress_bars():
        print(
            "Inference Embeddings: 100%|##########| 1/1 [00:00<00:00,  3.80it/s]", file=sys.stderr
        )
        print("pre tokenize:   0%|          | 0/1 [00:00<?, ?it/s]\rdone", file=sys.stderr)
        print("UserWarning: something the user should see", file=sys.stderr)
    err = capsys.readouterr().err
    assert "it/s" not in err and "#" not in err
    assert "done" in err and "UserWarning: something the user should see" in err
