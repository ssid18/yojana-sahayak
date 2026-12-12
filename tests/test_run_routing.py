"""The routing runner: the dev routing set, scoring, resume, and no way to the test split."""

import json
from pathlib import Path

import pytest

from app.agent.router import Route, RouterError
from app.llm.provider import LLMResponse
from eval import run_routing as rr


class FakeRouter:
    """Labels from a table (default: the expected label); an id in `fail` raises."""

    def __init__(self, labels: dict[str, str], fail: set[str] = frozenset()) -> None:
        self.labels, self.fail, self.seen = labels, fail, []

    def classify(self, message: str) -> tuple[Route, LLMResponse]:
        self.seen.append(message)
        if message in self.fail:
            raise RouterError("provider error: HTTP 429 (tokens per day)")
        response = LLMResponse(
            content="", model="fake", latency_s=0.5, prompt_tokens=300, completion_tokens=40
        )
        return Route(self.labels[message]), response


@pytest.fixture(scope="module")
def cases() -> list[rr.RoutingCase]:
    return rr.load_cases()


def test_the_routing_set(cases) -> None:  # noqa: ANN001
    assert len(cases) == 120
    dev = [c for c in cases if c.id.startswith("d")]
    assert len(dev) == 89 and not [c for c in cases if c.id.startswith("t")]
    by_label = {label: sum(c.expected == label for c in cases) for label in rr.LABELS}
    assert by_label == {"info": 85, "eligibility": 19, "out_of_scope": 16}
    for case_id in ("d027", "d059", "d087"):
        assert next(c for c in cases if c.id == case_id).expected == "eligibility"


def test_dev_ids_must_be_the_dev_question(tmp_path: Path) -> None:
    file = tmp_path / "routing.jsonl"
    row = {"id": "d001", "message": "Changed?", "expected": "info", "language": "en"}
    file.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not the dev question"):
        rr.load_cases(file)


def test_test_ids_are_refused(tmp_path: Path) -> None:
    file = tmp_path / "routing.jsonl"
    row = {"id": "t001", "message": "x", "expected": "info", "language": "en"}
    file.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        rr.load_cases(file)


def test_duplicate_ids_are_refused(tmp_path: Path) -> None:
    file = tmp_path / "routing.jsonl"
    row = {"id": "r001", "message": "x", "expected": "info", "language": "en"}
    file.write_text((json.dumps(row) + "\n") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        rr.load_cases(file)


def test_refused_counts_only_where_out_of_scope_is_wrong() -> None:
    cases = [
        rr.RoutingCase(id="r001", message="a", expected="info", language="en"),
        rr.RoutingCase(
            id="r002", message="b", expected="info", also_ok=["out_of_scope"], language="en"
        ),
        rr.RoutingCase(id="r003", message="c", expected="out_of_scope", language="en"),
    ]
    rows = [{"id": c.id, "expected": c.expected, "got": "out_of_scope"} for c in cases]
    run = {
        "run_id": "x",
        "model": "m",
        "reasoning_effort": "low",
        "prompt_version": "v",
        "routing_set_sha256": "0" * 64,
        "commit": "c",
    }
    assert "would be refused): 1" in rr.summarize(cases, rows, run)


def test_resume_refuses_a_changed_routing_set(tmp_path: Path, cases, monkeypatch) -> None:  # noqa: ANN001
    labels = {c.message: c.expected for c in cases}
    build, _ = make(labels, fail={cases[3].message})
    assert rr.main(["--out", str(tmp_path)], make_router=build) == 2
    run_id = next(tmp_path.iterdir()).name
    monkeypatch.setattr(rr, "_sha", lambda path: "f" * 64)
    build, fake = make(labels)
    assert rr.main(["--out", str(tmp_path), "--resume", run_id], make_router=build) == 1
    assert fake.seen == []


@pytest.mark.parametrize("option", ["--file", "--split", "--dataset"])
def test_there_is_no_option_to_read_another_file(option: str) -> None:
    with pytest.raises(SystemExit):
        rr.main([option, "x"])


def make(labels: dict[str, str], fail: set[str] = frozenset()):  # noqa: ANN201
    fake = FakeRouter(labels, fail)

    def build(args):  # noqa: ANN001, ANN202
        def stop() -> str | None:
            return "daily limit" if fake.fail & set(fake.seen) else None

        run = {"model": "fake", "reasoning_effort": "low", "prompt_version": "router_v1"}
        return fake, stop, run

    return build, fake


def test_a_run_and_its_summary(tmp_path: Path, cases, capsys) -> None:  # noqa: ANN001
    labels = {c.message: c.expected for c in cases}
    d027 = next(c for c in cases if c.id == "d027").message
    d060 = next(c for c in cases if c.id == "d060").message
    labels[d027] = "out_of_scope"  # refused: the error that matters
    labels[d060] = "eligibility"  # also ok
    build, _ = make(labels)
    assert rr.main(["--out", str(tmp_path)], make_router=build) == 0
    run_dir = next(tmp_path.iterdir())
    assert run_dir.name.endswith("_dev_routing")
    rows = rr.read_rows(run_dir / "results.jsonl")
    assert len(rows) == 120 and {r["got"] for r in rows} == set(rr.LABELS)
    summary = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "- Exact label: 118/120 (98.3%)" in summary
    assert "- Acceptable label (expected or also_ok): 119/120 (99.2%)" in summary
    assert "would be refused): 1" in summary
    assert f"- d027 WRONG: expected eligibility, got out_of_scope: {d027}" in summary
    assert "- d060 acceptable: expected info (also ok: eligibility), got eligibility" in summary
    assert "| eligibility | 0 | 18 | 1 | 0 |" in summary
    assert "Tokens: 36000 in, 4800 out" in summary
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert len(run["routing_set_sha256"]) == 64 and run["prompt_version"] == "router_v1"


def test_a_limit_stops_the_run_and_resume_finishes_it(tmp_path: Path, cases) -> None:  # noqa: ANN001
    labels = {c.message: c.expected for c in cases}
    tenth = cases[9].message
    build, _ = make(labels, fail={tenth})
    assert rr.main(["--out", str(tmp_path)], make_router=build) == 2
    run_dir = next(tmp_path.iterdir())
    rows = rr.read_rows(run_dir / "results.jsonl")
    assert len(rows) == 9 and cases[9].id not in {r["id"] for r in rows}  # retried later
    build, fake = make(labels)
    assert rr.main(["--out", str(tmp_path), "--resume", run_dir.name], make_router=build) == 0
    assert fake.seen[0] == tenth and len(fake.seen) == 111
    assert len(rr.read_rows(run_dir / "results.jsonl")) == 120


def test_errors_are_counted(tmp_path: Path, cases) -> None:  # noqa: ANN001
    labels = {c.message: c.expected for c in cases}
    first = cases[0].message

    class Flaky(FakeRouter):
        def classify(self, message: str):  # noqa: ANN201
            if message == first:
                raise RouterError("unusable router output")
            return super().classify(message)

    def build(args):  # noqa: ANN001, ANN202
        return (
            Flaky(labels),
            lambda: None,
            {"model": "f", "reasoning_effort": "low", "prompt_version": "v"},
        )

    assert rr.main(["--out", str(tmp_path)], make_router=build) == 0
    summary = (next(tmp_path.iterdir()) / "summary.md").read_text(encoding="utf-8")
    assert "- Errors (no label): 1" in summary and "  - error: unusable router output" in summary


def test_summarize_needs_an_existing_run(tmp_path: Path) -> None:
    assert rr.main(["--out", str(tmp_path), "--summarize", "nope"]) == 1
