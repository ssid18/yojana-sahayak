"""Ask a question; get a cited answer plus the integrity result (developer CLI).

    uv run python scripts/ask.py "What are the income limits under PMAY-U 2.0?"
    uv run python scripts/ask.py --scheme pmay_g "Which households are deleted?"
    uv run python scripts/ask.py -i            # interactive: model loaded once
    uv run python scripts/ask.py --json "..."  # full result as JSON

Read-only: opens the local Qdrant store (exclusive while running), never writes.
The integrity section is a developer view; warnings there are never shown to end users.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.rag.answer import ABSTAIN_MESSAGE, AnswerResult  # noqa: E402
from app.retrieval.schemes import SCHEME_LABELS  # noqa: E402


def _pages(start: int, end: int) -> str:
    return f"p.{start}" if start == end else f"pp.{start}-{end}"


def render(r: AnswerResult) -> str:
    out = ["=" * 78, f"Q: {r.question}"]
    if r.retrieval:
        scope = r.retrieval.scope
        desc = {
            "explicit": "explicit --scheme",
            "detected": "scheme named in question",
            "unscoped": "no scheme named: per-scheme retrieval over all indexed schemes",
        }[scope.mode]
        out.append(f"Scope: {desc} | queried: {', '.join(r.retrieval.queried) or 'none'}")
        if scope.not_indexed:
            out.append(f"  Named but not indexed: {', '.join(scope.not_indexed)}")
        if scope.warning:
            out.append(f"  WARNING: {scope.warning}")
    status = r.status.upper()
    if r.status == "abstained":
        status += f" ({r.abstain_source})"
    out.append(f"Status: {status}")
    if r.notices:  # answered results only; shown before the answer sentences
        out += ["", "Source notices (from sources.csv, not model output):"]
        out += [f"  {n.doc_id}: {n.text}" for n in r.notices]
    out += ["", "Answer:"]
    if r.status == "answered":
        for s in r.sentences:
            marks = "".join(f"[{n}]" for n in s.citation_numbers)
            out.append(f"  {s.text} {marks}".rstrip())
    elif r.status == "abstained":
        out.append(f"  {ABSTAIN_MESSAGE}")
        if r.abstain_reason:
            out.append(f"  Reason: {r.abstain_reason}")
    else:
        out.append(f"  ERROR: {r.error}")

    out += ["", "Citations:"]
    if not r.citations:
        out.append("  (none)")
    for c in r.citations:
        out.append(
            f"  [{c.number}] {c.chunk_id} · {SCHEME_LABELS[c.scheme_id]} ({c.scheme_id}) · "
            f"{c.document_title} · Section: {c.section} · {_pages(c.page_start, c.page_end)} · v{c.version}"
        )
        link = c.link or "link unavailable (no https source_url in the indexed payload)"
        checked = f" (source last checked {c.last_checked})" if c.last_checked else ""
        out.append(f"      {link}{checked}")

    if r.retrieval:
        cited = {c.chunk_id: c.number for c in r.citations}
        out += ["", f"Retrieved chunks ({len(r.retrieval.chunks)}), by scheme:"]
        for scheme_id in r.retrieval.queried:
            chunks = [c for c in r.retrieval.chunks if c.scheme_id == scheme_id]
            hits = r.retrieval.hits_per_scheme.get(scheme_id, 0)
            out.append(f"  {scheme_id}: {len(chunks)} in final set ({hits} candidates)")
            for c in chunks:
                p = c.payload
                flags = []
                if c.chunk_id in cited:
                    flags.append(f"cited [{cited[c.chunk_id]}]")
                if c.guaranteed:
                    flags.append("min-per-scheme")
                section = p.section if len(p.section) <= 60 else p.section[:59] + "…"
                out.append(
                    f"    {c.score:.3f}  {p.chunk_id}  {_pages(p.page_start, p.page_end):9s} "
                    f"{section}  {' '.join(flags)}".rstrip()
                )
        for note in r.retrieval.notes:
            out.append(f"  Note: {note}")

    out += ["", "Integrity (developer view):"]
    if not r.attempts:
        out.append("  LLM not called.")
    for a in r.attempts:
        state = (
            "unparseable"
            if not a.parsed
            else ("abstain" if a.abstain else ("valid" if not a.failures else "invalid"))
        )
        out.append(
            f"  Attempt {a.number}: {state} | {a.sentences} sentence(s) | {a.latency_s:.2f} s | "
            f"tokens {a.prompt_tokens} in / {a.completion_tokens} out "
            f"(reasoning {a.reasoning_tokens}) | finish {a.finish_reason}"
            + (f" | transport retries {a.transport_retries}" if a.transport_retries else "")
        )
        for rl in a.rate_limits:
            out.append(
                f"    rate limit (HTTP {rl['status']}): remaining {rl['remaining_requests']} req "
                f"/ {rl['limit_requests']} per day, {rl['remaining_tokens']} tok / "
                f"{rl['limit_tokens']} per min; reset {rl['reset_requests']} (req), "
                f"{rl['reset_tokens']} (tok); retry-after {rl['retry_after']}"
            )
        for f in a.failures:
            where = "answer" if f.sentence < 0 else f"sentence {f.sentence + 1}"
            chunk = f" {f.chunk_id}" if f.chunk_id else ""
            out.append(f"    - {where}: {f.rule}{chunk}: {f.detail}")
        for w in a.warnings:
            out.append(f"    ~ warning, sentence {w.sentence + 1}: {w.code}: {w.detail}")
    out.append(f"  Retry: {'yes' if r.retried else 'no'}")
    for d in r.dropped:
        out.append(f"  Dropped sentence {d.sentence + 1} ({', '.join(d.rules)}): {d.text}")
    for lc in r.labels_added:
        out.append(f"  Label added to sentence {lc.sentence + 1}: {SCHEME_LABELS[lc.scheme_id]}")
    for f in r.labels_rejected:
        out.append(f"  Label rejected, sentence {f.sentence + 1}: {f.detail}")
    for w in r.warnings:
        out.append(f"  Warning (final answer), sentence {w.sentence + 1}: {w.code}: {w.detail}")
    if not (r.dropped or r.labels_added or r.labels_rejected or r.warnings):
        out.append("  No drops, label changes or warnings.")
    t = r.timings_ms
    out.append(
        f"  Timing: retrieval {t.get('retrieval', 0):.0f} ms, LLM {t.get('llm', 0):.0f} ms, "
        f"total {t.get('total', t.get('retrieval', 0)):.0f} ms | model {r.model} | prompt {r.prompt_version}"
    )
    return "\n".join(out)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # redirected stdout on Windows defaults to cp1252
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("question", nargs="?")
    parser.add_argument("-i", "--interactive", action="store_true")
    parser.add_argument("--scheme", choices=sorted(SCHEME_LABELS), help="restrict to one scheme_id")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = parser.parse_args()
    if not args.interactive and not args.question:
        parser.error("give a question, or use -i")

    from app.config import get_settings
    from app.embeddings.bge_m3 import BGEM3Embedder
    from app.llm.provider import GroqProvider
    from app.logging_config import configure_logging
    from app.rag.answer import answer_question, load_notices
    from app.rag.citations import qdrant_lookup
    from app.retrieval.dense import ScopeError
    from app.retrieval.factory import build_retriever
    from app.vectorstore import open_client
    from ingestion.manifest import current_row, load_manifest

    settings = get_settings()
    configure_logging(settings)
    rows = load_manifest(settings.manifest_csv)
    manifest = {d: current_row(rows, d) for d in {r.doc_id for r in rows}}
    indexed = sorted({r.scheme_id for r in manifest.values()})
    if not indexed:
        print("Nothing indexed yet (data/manifest.csv is empty).")
        return 1
    print("Loading embedding model…", file=sys.stderr)
    embedder = BGEM3Embedder(settings)
    llm = GroqProvider(settings)

    with open_client(settings) as client:
        retriever = build_retriever(client, embedder, settings, indexed)
        lookup = qdrant_lookup(client, settings.qdrant_collection)

        def ask(question: str) -> None:
            try:
                result = answer_question(
                    question,
                    retriever=retriever,
                    llm=llm,
                    lookup=lookup,
                    manifest=manifest,
                    scheme=args.scheme,
                    top_k=args.top_k,
                    prompt_version=settings.llm_prompt_version,
                    notices=load_notices(settings.sources_csv),  # read at answer time
                )
            except ScopeError as exc:
                print(f"ERROR: {exc}")
                return
            print(result.model_dump_json(indent=2) if args.json else render(result), flush=True)

        if not args.interactive:
            ask(args.question)
            return 0
        print(
            f"Indexed schemes: {', '.join(indexed)}. Blank line or 'quit' to exit.", file=sys.stderr
        )
        while True:
            try:
                question = input("\nQuestion> ").strip()
            except EOFError:
                break
            if not question or question.lower() in {"quit", "exit"}:
                break
            ask(question)
    llm.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
