"""Fakes for the judge tests: a fictional answer run, dataset and chunk files on disk,
and a scripted Groq-style judge behind an in-process transport. Fictional content only.

Every field the judge must never see carries a SENTINEL string, so an isolation test only
has to search the judge's messages for "SENTINEL".
"""

import json
import re
from pathlib import Path

import httpx

ANSWER_RUN = "20261108T000000Z_dev_full"
GROQ_KEY = "gsk_" + "J" * 40
DOCS = {"pm_kisan": "doc_kisan", "pmay_g": "doc_gramin", "pmay_u": "doc_urban"}
CHUNKS = {
    "k01": ("pm_kisan", "Test Scheme Kappa pays members 600 coins a year."),
    "k02": ("pm_kisan", "Test Scheme Kappa had a cut-off date of 01.01.2001 for five years."),
    "g01": ("pmay_g", "Test Scheme Gamma builds one green house per family."),
    "u01": ("pmay_u", "Test Scheme Alpha gives each member a blue card."),
    "u02": ("pmay_u", "The blue card is valid for two years."),
    "u03": ("pmay_u", "Applications are reviewed within two weeks."),
    "u09": ("pmay_u", "SENTINEL_UNCITED passage text that no answer cites."),
}
NOTICE_KISAN = "This document is dated 2001; its five-year window has ended."
SOURCES_SENTINEL = "SENTINEL_SOURCES_CSV notice for an uncited document"


def rec(rid: str, behaviour: str, **kw) -> dict:  # noqa: ANN003
    return {
        "id": rid,
        "question": f"Fictional question {rid} about Test Scheme Alpha?",
        "language": "en",
        "script": "Latn",
        "expected_schemes": ["pmay_u"],
        "categories": ["single_fact"],
        "expected_behaviour": behaviour,
        "expected_key_facts": ["Each member gets a blue card"],
        "must_not_contain": [],
        "expected_source_docs": ["doc_urban"],
        "gold_chunk_ids": ["u09"],
        "needs_verification": False,
        "notes": "SENTINEL_NOTES",
        "status": "ready",
        "gold_mode": "any",
    } | kw


RECORDS = [
    rec(
        "d001",
        "answer_with_staleness",
        expected_schemes=["pm_kisan"],
        expected_source_docs=["doc_kisan"],
        expected_key_facts=["The cut-off was 01.01.2001", "Members get 600 coins"],
        must_not_contain=["the cut-off rule stated as current"],
    ),
    rec(
        "d002",
        "answer",
        language="hi-Latn",
        expected_key_facts=["Each member gets a blue card", "The card lasts two years"],
    ),
    rec("d003", "correct_premise", expected_key_facts=["Reviews take two weeks"]),
    rec(
        "d004",
        "per_scheme",
        expected_schemes=["pmay_u", "pmay_g"],
        expected_source_docs=["doc_urban", "doc_gramin"],
        expected_key_facts=["Alpha: blue card", "Gamma: green house"],
    ),
    rec(
        "d005",
        "abstain",
        expected_key_facts=[],
        expected_source_docs=[],
        gold_chunk_ids=[],
        gold_mode=None,
    ),
    rec(
        "d006",
        "abstain",
        expected_key_facts=[],
        expected_source_docs=[],
        gold_chunk_ids=[],
        gold_mode=None,
        must_not_contain=["any number"],
    ),
    rec("d007", "answer", language="hinglish"),
    rec(
        "d008",
        "follow_up",
        expected_key_facts=["Asks for the member's state"],
        expected_source_docs=[],
        gold_chunk_ids=[],
        gold_mode=None,
    ),
]
IDS = [r["id"] for r in RECORDS]


def sentence(
    text: str, factual: bool, chunks: list[str], numbers: list[int], scheme: str | None
) -> dict:
    return {
        "text": text,
        "is_factual": factual,
        "chunk_ids": chunks,
        "citation_numbers": numbers,
        "scheme_id": scheme,
    }


ANSWERS = {
    "d001": {
        "sentences": [
            sentence("PM-KISAN: The cut-off date was 01.01.2001.", True, ["k02"], [1], "pm_kisan"),
            sentence(
                "PM-KISAN: The documents do not cover the current rule.",
                False,
                ["k02"],
                [1],
                "pm_kisan",
            ),
            sentence("PM-KISAN: Members get 600 coins a year.", True, ["k01"], [2], "pm_kisan"),
        ],
        "notices": [{"doc_id": "doc_kisan", "text": NOTICE_KISAN}],
    },
    "d002": {
        "sentences": [
            sentence(
                "PMAY-U: Each member gets a blue card valid for two years.",
                True,
                ["u01", "u02"],
                [1, 2],
                "pmay_u",
            )
        ],
        "notices": [],
    },
    "d003": {
        "sentences": [
            sentence("PMAY-U: The documents do not mention three months.", False, [], [], "pmay_u"),
            sentence(
                "PMAY-U: Applications are reviewed within two weeks.", True, ["u03"], [1], "pmay_u"
            ),
        ],
        "notices": [],
    },
    "d004": {
        "sentences": [
            sentence("PMAY-U: Each member gets a blue card.", True, ["u01"], [1], "pmay_u"),
            sentence("PMAY-G: Each family gets one green house.", True, ["g01"], [2], "pmay_g"),
        ],
        "notices": [],
    },
    "d006": {
        "sentences": [sentence("PMAY-U: The card costs 5 coins.", True, ["u01"], [1], "pmay_u")],
        "notices": [],
    },
    "d008": {
        "sentences": [sentence("Please tell me your state.", False, [], [], None)],
        "notices": [],
    },
}
ABSTAINED = {"d005": "model", "d007": "no_factual"}


def result_row(record: dict, gold_in_context: bool = True) -> dict:
    """An answer-run results line with sentinels in every field the judge must not see."""
    rid = record["id"]
    answered = rid in ANSWERS
    answer = ANSWERS.get(rid, {"sentences": [], "notices": []})
    factual = sum(1 for s in answer["sentences"] if s["is_factual"])
    notice_docs = [n["doc_id"] for n in answer["notices"]]
    return {
        "id": rid,
        "question": record["question"],
        "record_status": record["status"],
        "expected_behaviour": record["expected_behaviour"],
        "language": record["language"],
        "script": record["script"],
        "categories": record["categories"],
        "expected_schemes": record["expected_schemes"],
        "gold_mode": record["gold_mode"],
        "gold_chunk_ids": ["SENTINEL_GOLD"],
        "ranked": [{"chunk_id": "u09", "scheme_id": "pmay_u", "score": 0.987654}],
        "context": ["u09", *{c for s in answer["sentences"] for c in s["chunk_ids"]}],
        "metrics": {"recall_at_5": 0.5, "gold_in_context": gold_in_context},
        "status": "answered" if answered else "abstained",
        "error": None,
        "answer": {
            "status": "answered" if answered else "abstained",
            "abstain_source": None if answered else ABSTAINED.get(rid, "model"),
            "abstain_reason": "SENTINEL_ABSTAIN_REASON",
            "sentences": answer["sentences"],
            "citations": [],
            "notices": answer["notices"],
            "attempts": [{"completion_tokens": 300, "finish_reason": "stop"}],
            "dropped": [{"sentence": 9, "text": "SENTINEL_DROPPED", "rules": ["R3"]}],
            "warnings": [{"code": "W1", "detail": "SENTINEL_WARNING"}],
        },
        "provisional": {
            "abstention": {
                "classification": (
                    "abstention"
                    if not answered
                    else ("non_abstention" if factual else "needs_judge")
                ),
                "basis": "SENTINEL_PROVISIONAL",
            },
            "staleness": {
                "notices_shown": notice_docs,
                "notice_for_expected_docs": [
                    d for d in record["expected_source_docs"] if d in notice_docs
                ]
                if record["expected_behaviour"] == "answer_with_staleness"
                else None,
            },
            "blocking": [],
        },
        "pacing": {
            "calls": [
                {
                    "estimated_prompt_tokens": 100,
                    "prompt_tokens": 90,
                    "completion_tokens": 300,
                    "http_statuses": ["200"],
                    "transport_retries": 0,
                    "discarded_model_output": {
                        "parsed": True,
                        "abstain": False,
                        "sentences": [
                            {
                                "text": "SENTINEL_DISCARDED off-topic",
                                "is_factual": True,
                                "citations": ["u09"],
                            }
                        ],
                    },
                }
            ],
            "requests": 1,
            "wait_s": 0.0,
        },
        "timings_ms": {"retrieval": 1.0, "llm": 1.0, "total": 2.0, "wall": 2.0},
        "completed_at": "2026-11-08T00:00:00+00:00",
    }


def build_env(settings, tmp_path: Path, records: list[dict] | None = None) -> dict:  # noqa: ANN001
    """Manifest, chunk files and sources.csv; the dev file; a complete answer run."""
    import csv
    import hashlib

    from eval.run_eval import current_documents
    from ingestion.embed_index import chunks_path
    from ingestion.manifest import ManifestRow, append_row
    from ingestion.sources import COLUMNS as SOURCE_COLUMNS

    records = records or RECORDS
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
        chunk_records = [
            {
                "chunk_id": cid,
                "doc_id": doc,
                "scheme_id": scheme,
                "document_title": f"Test document {doc}",
                "section": "Test section",
                "page_start": 3,
                "page_end": 4 if cid == "u02" else 3,
                "text": text,
            }
            for cid, (s, text) in CHUNKS.items()
            if s == scheme
        ]
        path = chunks_path(settings.processed_dir / doc / "v1")
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(chunk_records), encoding="utf-8")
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
                    "staleness_notice": SOURCES_SENTINEL if doc == "doc_gramin" else "",
                }
            )
    dev = tmp_path / "sets" / "dev.jsonl"
    dev.parent.mkdir(parents=True)
    data = "".join(json.dumps(r) + "\n" for r in records).encode("utf-8")
    dev.write_bytes(data)
    out = tmp_path / "runs"
    run_dir = out / ANSWER_RUN
    run_dir.mkdir(parents=True)
    rows = [result_row(r, gold_in_context=r["id"] != "d007") for r in records]
    (run_dir / "results.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    fp = {
        "dataset_sha256": hashlib.sha256(data).hexdigest(),
        "selection": [r["id"] for r in records],
        "index": {"documents": current_documents(settings)},
    }
    run = {
        "run_id": ANSWER_RUN,
        "mode": "full",
        "split": "dev",
        "status": "complete",
        "fingerprint": fp,
        "fingerprint_sha256": hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest(),
        "settings": {"llm_max_completion_tokens": 2048},
    }
    (run_dir / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    spot = {"run_id": ANSWER_RUN, "entries": [{"id": "d002"}]}
    (run_dir / "spot_check.json").write_text(json.dumps(spot), encoding="utf-8")
    return {"settings": settings, "dev": dev, "out": out, "answer_dir": run_dir}


def snapshot(folder: Path) -> dict[str, tuple[bytes, int]]:
    """Bytes and modification time of every file in a folder."""
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(folder.iterdir())}


# ---------------------------------------------------------------- scripted judge

HEADERS = {
    "x-ratelimit-limit-requests": "1000",
    "x-ratelimit-limit-tokens": "8000",
    "x-ratelimit-remaining-requests": "990",
    "x-ratelimit-remaining-tokens": "7900",
    "x-ratelimit-reset-requests": "2h",
    "x-ratelimit-reset-tokens": "1s",
}


def _section(user: str, header: str) -> list[str]:
    block = user.split(header, 1)[1].split("\n\n", 1)[0]
    return [line for line in block.strip().split("\n") if line.startswith("[")]


def default_behaviour(user: str) -> dict:
    """A valid behaviour output for the message: every fact present in sentence 0."""
    rid = re.search(r"Record ID: (\S+)", user).group(1)
    facts = _section(user, "Expected key facts:\n")
    items = _section(user, "Must-not-contain items:\n")
    sentences = _section(user, "Answer sentences:\n")
    applies = re.search(r"Optional fields that apply: (.*)", user).group(1)
    applies = [] if applies == "(none)" else applies.split(", ")
    values = {
        "premise_corrected": True,
        "staleness_flagged": True,
        "expired_rule_applied_as_current": False,
        "per_scheme_separated": True,
    }
    return {
        "question_id": rid,
        "key_facts": [
            {"index": i, "label": "present", "sentences": [0]} for i in range(len(facts))
        ],
        "must_not_contain_violations": [
            {"index": i, "violated": False, "evidence": ""} for i in range(len(items))
        ],
        "sentences": [{"index": i, "sentence_type": "scheme_fact"} for i in range(len(sentences))],
        **{k: (v if k in applies else None) for k, v in values.items()},
        "abstention_classification": (
            "non_abstention" if "abstention_classification: applies" in user else "not_applicable"
        ),
        "reason": "Fictional reason.",
    }


def default_citation(user: str) -> dict:
    rid = re.search(r"Record ID: (\S+)", user).group(1)
    index = int(re.search(r"Sentence index: (\d+)", user).group(1))
    chunks = re.findall(r"\[chunk_id: (\S+)\]", user)
    return {
        "question_id": rid,
        "sentence_index": index,
        "support": "full",
        "citations": [{"chunk_id": c, "support": "full"} for c in chunks],
    }


class JudgeServer:
    """Groq-style responses. `script[(id, call, sentence)]` is a list of overrides used in
    order: a dict (the output), a str (raw content) or a callable(request) -> Response."""

    def __init__(self) -> None:
        self.bodies: list[dict] = []
        self.script: dict[tuple, list] = {}

    def handler(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == f"Bearer {GROQ_KEY}"
        body = json.loads(request.content)
        self.bodies.append(body)
        call = (
            "behaviour"
            if body["response_format"]["json_schema"]["name"] == "judge_behaviour"
            else "citation"
        )
        user = body["messages"][1]["content"]
        rid = re.search(r"Record ID: (\S+)", user).group(1)
        sentence = (
            None if call == "behaviour" else int(re.search(r"Sentence index: (\d+)", user).group(1))
        )
        queue = self.script.get((rid, call, sentence))
        override = queue.pop(0) if queue else None
        if callable(override):
            return override(request)
        if override is None:
            content = json.dumps(
                default_behaviour(user) if call == "behaviour" else default_citation(user)
            )
        elif isinstance(override, dict):
            content = json.dumps(override)
        else:
            content = override
        return ok(content)

    def calls(self, kind: str) -> list[dict]:
        name = f"judge_{kind}"
        return [b for b in self.bodies if b["response_format"]["json_schema"]["name"] == name]


def ok(content: str, finish: str = "stop") -> httpx.Response:
    body = {
        "model": "openai/gpt-oss-20b",
        "choices": [{"message": {"content": content}, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": 1200,
            "completion_tokens": 400,
            "completion_tokens_details": {"reasoning_tokens": 200},
        },
    }
    return httpx.Response(200, json=body, headers=HEADERS)


def tpd_429(request: httpx.Request) -> httpx.Response:
    """A daily-limit 429 whose body names an organisation and a key (never kept)."""
    message = (
        "Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01abcdefgh23` "
        "on tokens per day (TPD): Limit 200000, Used 199500, Requested 4500. "
        "Please try again in 2m3.5s. key gsk_" + "Z" * 30
    )
    body = {"error": {"message": message, "type": "tokens", "code": "rate_limit_exceeded"}}
    return httpx.Response(429, json=body, headers={**HEADERS, "retry-after": "400"})


def tpm_429(request: httpx.Request) -> httpx.Response:
    message = (
        "Rate limit reached on tokens per minute (TPM): Limit 8000, Used 7900, Requested 4500."
    )
    body = {"error": {"message": message}}
    return httpx.Response(429, json=body, headers={**HEADERS, "retry-after": "2"})


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds
