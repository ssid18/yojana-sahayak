"""Retrieval smoke test (no LLM): dense search over current chunks, not filtered by scheme.

    uv run python scripts/index_smoke.py [--top 5]

Prints the top results per question with scheme_id, document, pages, score and a
snippet, and writes the same to data/reports/smoke_<run>.md. It asserts nothing: the
point is to see whether results look relevant and whether schemes leak into each other.
The questions ask; they contain no scheme facts. Step 4 builds real retrieval.
"""

import argparse
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.embeddings.bge_m3 import BGEM3Embedder  # noqa: E402
from app.vectorstore import DENSE, open_client  # noqa: E402

QUESTIONS = [
    ("pm_kisan", "Who is excluded from PM-KISAN benefits?"),
    ("pm_kisan", "How is the PM-KISAN benefit transferred to farmers?"),
    ("pm_kisan", "How are PM-KISAN beneficiaries identified and verified?"),
    ("pmay_u", "What are the income limits for EWS, LIG and MIG under PMAY-U 2.0?"),
    ("pmay_u", "How are instalments released under Beneficiary Led Construction?"),
    ("pmay_u", "What is the Interest Subsidy Scheme in PMAY-U 2.0?"),
    ("pmay_g", "Which households are deleted after the Awaas+ 2024 survey?"),
    ("pmay_g", "Who decides on the deletion of ineligible households in a district?"),
    ("pmay_g", "What are the steps in the block login for deleting an entry?"),
    ("(ambiguous)", "Who is not eligible for a house under the housing scheme?"),
]


def snippet(text: str, n: int = 150) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= n else flat[:n] + "…"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()

    from qdrant_client import models

    settings = get_settings()
    t0 = time.perf_counter()
    embedder = BGEM3Embedder(settings)
    load_s = time.perf_counter() - t0
    current = models.Filter(
        must=[models.FieldCondition(key="is_current", match=models.MatchValue(value=True))]
    )
    lines = [
        f"# Retrieval smoke test {datetime.now(UTC):%Y-%m-%dT%H:%MZ}",
        "",
        f"Dense only, is_current=true, no scheme filter, top {args.top}. "
        f"Model load {load_s:.1f} s.",
    ]
    with open_client(settings) as client:
        for intended, question in QUESTIONS:
            t1 = time.perf_counter()
            vector = embedder.embed_query(question).dense
            hits = client.query_points(
                settings.qdrant_collection,
                query=vector,
                using=DENSE,
                query_filter=current,
                limit=args.top,
                with_payload=True,
            ).points
            ms = (time.perf_counter() - t1) * 1000
            schemes = [h.payload["scheme_id"] for h in hits]
            other = sum(1 for s in schemes if s != intended) if intended.startswith("p") else None
            lines += [
                "",
                f"## [{intended}] {question}",
                f"_{ms:.0f} ms; results from other schemes: {other if other is not None else 'n/a'}_",
                "",
                "| # | score | scheme_id | doc_id | pages | section | snippet |",
                "|---|---|---|---|---|---|---|",
            ]
            for rank, h in enumerate(hits, start=1):
                p = h.payload
                pages = (
                    f"{p['page_start']}"
                    if p["page_start"] == p["page_end"]
                    else f"{p['page_start']}-{p['page_end']}"
                )
                section = snippet(p["section"], 60).replace("|", "/")
                lines.append(
                    f"| {rank} | {h.score:.3f} | {p['scheme_id']} | {p['doc_id']} | {pages} "
                    f"| {section} | {snippet(p['text']).replace('|', '/')} |"
                )
    text = "\n".join(lines) + "\n"
    print(text)
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    out = settings.reports_dir / f"smoke_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.md"
    out.write_text(text, encoding="utf-8")
    print(f"Smoke report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
