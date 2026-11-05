"""Gold-label helper (developer CLI): candidate chunks for an eval question, so a person
can choose gold_chunk_ids by hand.

    uv run python scripts/label_gold.py --id d031              # candidates for a dev record
    uv run python scripts/label_gold.py --question "..."       # ad hoc; reads no dataset file
    uv run python scripts/label_gold.py --grep "carpet area"   # regex over current chunks
    uv run python scripts/label_gold.py --show <chunk_id> [--context 1]
    uv run python scripts/label_gold.py -i                     # interactive
    uv run python scripts/label_gold.py --id d031 --ranked     # dev only: scores, retrievers
    uv run python scripts/label_gold.py --split test --file <path outside the repo> --id t005

Candidates are the union of dense search (BGE-M3, top --k per indexed scheme, current
chunks only) and BM25 over the current chunk files (top --k per scheme). By default they
are listed in document order with no scores, ranks or retriever names, so labelling is not
steered toward the dense baseline; --ranked (dev only) shows them. [gold] marks chunks
already in the record's gold_chunk_ids: existing human labels only, never a suggestion.

The helper never writes files, never changes a dataset and never selects or suggests gold
labels. --split test needs --file outside the repository and a typed confirmation before
the file is read. The local Qdrant store is opened only for dense search (exclusive while
open, as for scripts/ask.py).
"""

import argparse
import io
import math
import re
import sys
import textwrap
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager, redirect_stderr
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import PROJECT_ROOT, Settings, get_settings  # noqa: E402
from eval.dataset import (  # noqa: E402
    ConfirmationRefused,
    EvalQuestion,
    GoldIndexError,
    authorize_split,
    current_chunks,
    source_doc_ids,
    validate_file,
)

K1, B = 1.2, 0.75
PREVIEW_CHARS = 600
NEIGHBOUR_CHARS = 400
RECORD_ID = re.compile(r"[dt][0-9]{3}")
# Word characters plus the Devanagari block (its vowel signs are combining marks, which
# \w alone would split words on), without the danda punctuation marks.
TOKEN = re.compile(r"[\wऀ-ॣ०-ॿ]+")

# (question, scheme_ids, k) -> scheme_id -> [(chunk_id, score)], best first
DenseSearch = Callable[[str, list[str], int], dict[str, list[tuple[str, float]]]]
Results = dict[str, list[tuple[str, float]]]


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.casefold())


def searchable(chunk: dict) -> str:
    """The text that was embedded: context header + body."""
    return f"{chunk['context_header']}\n{chunk['text']}"


def doc_order(chunk: dict) -> tuple:
    return (chunk["scheme_id"], chunk["doc_id"], chunk["version"], chunk["chunk_index"])


# ---------------------------------------------------------------- retrieval


class BM25:
    """Okapi BM25 (k1=1.2, b=0.75) over the current chunks, standard library only.
    Unique query terms; idf = ln(1 + (N - df + 0.5) / (df + 0.5))."""

    def __init__(self, chunks: Iterable[dict], k1: float = K1, b: float = B) -> None:
        self.k1, self.b = k1, b
        self.chunks = sorted(chunks, key=doc_order)
        self.tf = [Counter(tokenize(searchable(c))) for c in self.chunks]
        self.length = [sum(tf.values()) for tf in self.tf]
        n = len(self.chunks)
        self.avg_length = (sum(self.length) / n if n else 0.0) or 1.0
        df = Counter(term for tf in self.tf for term in tf)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def score(self, query: str) -> dict[str, float]:
        """chunk_id -> score, for chunks that contain at least one query term."""
        terms = set(tokenize(query)) & self.idf.keys()
        out: dict[str, float] = {}
        for chunk, tf, length in zip(self.chunks, self.tf, self.length, strict=True):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_length)
            s = sum(self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in terms if tf[t])
            if s > 0:
                out[chunk["chunk_id"]] = s
        return out

    def search(self, query: str, k: int) -> Results:
        """Top k per scheme, best first; ties keep document order."""
        scores = self.score(query)
        by_scheme: Results = {}
        for chunk in self.chunks:  # document order; the stable sort keeps it for ties
            if chunk["chunk_id"] in scores:
                hit = (chunk["chunk_id"], scores[chunk["chunk_id"]])
                by_scheme.setdefault(chunk["scheme_id"], []).append(hit)
        return {s: sorted(hits, key=lambda h: -h[1])[:k] for s, hits in by_scheme.items()}


def dense_search(
    client, collection: str, vector: list[float], schemes: list[str], k: int
) -> Results:  # noqa: ANN001
    """Top k per scheme from Qdrant, current chunks only (one filtered query per scheme)."""
    from qdrant_client import models

    from app.vectorstore import DENSE

    out: Results = {}
    for scheme_id in schemes:
        flt = models.Filter(
            must=[
                models.FieldCondition(key="is_current", match=models.MatchValue(value=True)),
                models.FieldCondition(key="scheme_id", match=models.MatchValue(value=scheme_id)),
            ]
        )
        points = client.query_points(
            collection,
            query=vector,
            using=DENSE,
            query_filter=flt,
            limit=k,
            with_payload=["chunk_id"],
        ).points
        out[scheme_id] = [(p.payload["chunk_id"], p.score) for p in points]
    return out


@dataclass
class Candidate:
    chunk: dict
    dense: tuple[int, float] | None = None  # (rank within its scheme, score)
    bm25: tuple[int, float] | None = None


def merge(
    chunks: dict[str, dict], dense: Results, bm25: Results
) -> tuple[list[Candidate], list[str]]:
    """Union of both result sets, plus chunk_ids that are not in the current chunk files."""
    found: dict[str, Candidate] = {}
    missing: set[str] = set()
    for source, results in (("dense", dense), ("bm25", bm25)):
        for hits in results.values():
            for rank, (chunk_id, score) in enumerate(hits, 1):
                if chunk_id not in chunks:
                    missing.add(chunk_id)
                    continue
                candidate = found.setdefault(chunk_id, Candidate(chunks[chunk_id]))
                setattr(candidate, source, (rank, score))
    return list(found.values()), sorted(missing)


# ---------------------------------------------------------------- rendering


def pages(chunk: dict) -> str:
    start, end = chunk["page_start"], chunk["page_end"]
    return f"p.{start}" if start == end else f"pp.{start}-{end}"


def locator(chunk: dict) -> str:
    return (
        f"{chunk['doc_id']} v{chunk['version']} chunk {chunk['chunk_index']} · {pages(chunk)} "
        f"· Section: {chunk['section']}"
    )


def text_block(text: str, full: bool, limit: int, indent: int) -> list[str]:
    pad = " " * indent
    if full:
        return [pad + line.rstrip() for line in text.strip().splitlines()]
    flat = " ".join(text.split())
    if len(flat) > limit:
        flat = f"{flat[:limit]}… [+{len(flat) - limit} chars]"
    return textwrap.wrap(flat, 100, initial_indent=pad, subsequent_indent=pad)


def _ranked_key(c: Candidate) -> tuple:
    dense = c.dense[0] if c.dense else 10**6
    bm25 = c.bm25[0] if c.bm25 else 10**6
    return (c.chunk["scheme_id"], min(dense, bm25), dense, bm25, doc_order(c.chunk))


def render_candidates(
    candidates: list[Candidate], *, ranked: bool, gold: frozenset[str], full: bool
) -> list[str]:
    """Blind view (default): document order, no scores, ranks or retriever names.
    Ranked view (dev only): best rank first within each scheme, with scores."""
    if ranked:
        ordered = sorted(candidates, key=_ranked_key)
        lines = [f"Candidates: {len(candidates)}, ranked within each scheme (--ranked)"]
    else:
        ordered = sorted(candidates, key=lambda c: doc_order(c.chunk))
        lines = [f"Candidates: {len(candidates)}, in document order"]
    per_scheme = Counter(c.chunk["scheme_id"] for c in candidates)
    scheme = None
    for c in ordered:
        chunk = c.chunk
        if chunk["scheme_id"] != scheme:
            scheme = chunk["scheme_id"]
            lines += ["", f"  {scheme} ({per_scheme[scheme]})"]
        head = f"    {chunk['chunk_id']}" + (" [gold]" if chunk["chunk_id"] in gold else "")
        if ranked:
            found = []
            if c.dense:
                found.append(f"dense #{c.dense[0]} {c.dense[1]:.3f}")
            if c.bm25:
                found.append(f"bm25 #{c.bm25[0]} {c.bm25[1]:.2f}")
            head += " · " + " · ".join(found)
        lines += [head, f"      {locator(chunk)}"]
        lines += text_block(chunk["text"], full, PREVIEW_CHARS, 6)
    return lines


def render_record(r: EvalQuestion, chunks: dict[str, dict]) -> list[str]:
    lines = [
        "=" * 78,
        f"{r.id} · {r.language}/{r.script} · {r.expected_behaviour} · {r.status}",
        f"Q: {r.question}",
        f"Expected schemes: {', '.join(r.expected_schemes) or '(none)'}",
        f"Expected source docs: {', '.join(r.expected_source_docs) or '(none)'}",
        "Key facts:" + ("" if r.expected_key_facts else " (none)"),
    ]
    lines += [f"  - {fact}" for fact in r.expected_key_facts]
    if r.must_not_contain:
        lines.append("Must not contain: " + "; ".join(r.must_not_contain))
    if r.notes:
        lines.append(f"Notes: {r.notes}")
    lines.append(
        f"Existing gold labels (gold_mode {r.gold_mode or 'null'}):"
        + ("" if r.gold_chunk_ids else " none")
    )
    for chunk_id in r.gold_chunk_ids:
        where_found = (
            locator(chunks[chunk_id]) if chunk_id in chunks else "not in the current chunk files"
        )
        lines.append(f"  {chunk_id} · {where_found}")
    return lines


# ---------------------------------------------------------------- helper


HELP = """Commands:
  <record id>          candidates for a record in the loaded dataset (e.g. d031)
  ask <question>       candidates for an ad-hoc question
  keyword <terms>      keyword search with your own terms
  grep <regex>         regex search over the current chunks (document order)
  show <chunk_id> [n]  a chunk with n neighbouring chunks on each side
  help                 this list
  quit                 exit (a blank line also exits)"""


class Helper:
    def __init__(
        self,
        chunks: dict[str, dict],
        *,
        split: str = "dev",
        ranked: bool = False,
        k: int = 15,
        context: int = 1,
        full: bool = False,
        max_matches: int = 50,
        records: dict[str, EvalQuestion] | None = None,
        dense_factory: Callable[[], DenseSearch] | None = None,
    ) -> None:
        if ranked and split == "test":
            raise ValueError("--ranked is dev only")
        self.chunks = chunks
        self.ranked, self.k, self.context, self.full = ranked, k, context, full
        self.max_matches = max_matches
        self.records = records or {}
        self.ordered = sorted(chunks.values(), key=doc_order)
        self.schemes = sorted({c["scheme_id"] for c in self.ordered})
        self.bm25 = BM25(self.ordered)
        self._dense_factory = dense_factory
        self._dense: DenseSearch | None = None

    def _dense_results(self, question: str) -> Results:
        if self._dense is None:  # loaded on first use: grep, show and keyword never need it
            if self._dense_factory is None:
                raise RuntimeError("dense search is not available")
            self._dense = self._dense_factory()
        return self._dense(question, self.schemes, self.k)

    def _render(
        self, candidates: list[Candidate], missing: list[str], gold: frozenset[str]
    ) -> list[str]:
        lines = render_candidates(candidates, ranked=self.ranked, gold=gold, full=self.full)
        if missing:
            lines += [
                "",
                f"Note: {len(missing)} retrieved chunk_id(s) are not in the current chunk files "
                "(index and chunk files out of sync; run `python -m ingestion.run verify`): "
                + ", ".join(missing),
            ]
        return lines

    def candidates(self, question: str, gold: frozenset[str] = frozenset()) -> list[str]:
        found, missing = merge(
            self.chunks, self._dense_results(question), self.bm25.search(question, self.k)
        )
        return self._render(found, missing, gold)

    def record(self, record_id: str) -> list[str]:
        if record_id not in self.records:
            return [
                f"No record {record_id} in the loaded dataset (records that fail to parse are not loaded)"
            ]
        r = self.records[record_id]
        return (
            render_record(r, self.chunks)
            + [""]
            + self.candidates(r.question, frozenset(r.gold_chunk_ids))
        )

    def ask(self, question: str) -> list[str]:
        return ["=" * 78, f"Q (ad hoc): {question}", "", *self.candidates(question)]

    def keyword(self, terms: str) -> list[str]:
        found, missing = merge(self.chunks, {}, self.bm25.search(terms, self.k))
        return [
            "=" * 78,
            f"Keyword search for: {terms}",
            "",
            *self._render(found, missing, frozenset()),
        ]

    def grep(self, pattern: str) -> list[str]:
        try:
            rx = re.compile(pattern, re.IGNORECASE)
        except re.error as exc:
            return [f"Invalid regex {pattern!r}: {exc}"]
        hits = [(c, m) for c in self.ordered if (m := rx.search(searchable(c)))]
        shown = hits[: self.max_matches]
        lines = [
            "=" * 78,
            f"grep /{pattern}/ (case-insensitive): {len(hits)} chunk(s), document order"
            + (f"; showing the first {len(shown)}" if len(hits) > len(shown) else ""),
        ]
        for chunk, m in shown:
            text = searchable(chunk)
            snippet = " ".join(text[max(0, m.start() - 80) : m.end() + 80].split())
            lines += [f"  {chunk['chunk_id']} · {locator(chunk)}", f"      …{snippet}…"]
        return lines

    def show(self, chunk_ids: list[str], n: int | None = None) -> list[str]:
        n = self.context if n is None else n
        lines: list[str] = []
        for chunk_id in chunk_ids:
            if chunk_id not in self.chunks:
                lines.append(f"Unknown chunk_id {chunk_id}: not in the current chunk files")
                continue
            target = self.chunks[chunk_id]
            same_doc = [
                c
                for c in self.ordered
                if (c["doc_id"], c["version"]) == (target["doc_id"], target["version"])
            ]
            i = same_doc.index(target)
            lines.append("=" * 78)
            for c in same_doc[max(0, i - n) : i + n + 1]:
                is_target = c is target
                lines.append(f"{'>>' if is_target else '  '} {c['chunk_id']} · {locator(c)}")
                if is_target:
                    lines.append(f"   Context header: {c['context_header']}")
                lines += text_block(c["text"], self.full or is_target, NEIGHBOUR_CHARS, 3)
        return lines

    def interactive(
        self, read: Callable[[str], str] | None = None, write: Callable[[str], None] = print
    ) -> None:
        read = read or input
        write(HELP)
        while True:
            try:
                line = read("\nlabel> ").strip()
            except EOFError:
                break
            if not line or line in {"quit", "exit"}:
                break
            command, _, rest = line.partition(" ")
            rest = rest.strip()
            if command == "help":
                out = [HELP]
            elif command == "ask" and rest:
                out = self.ask(rest)
            elif command == "keyword" and rest:
                out = self.keyword(rest)
            elif command == "grep" and rest:
                out = self.grep(rest)
            elif command == "show" and rest:
                parts = rest.split()
                n = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
                out = self.show([parts[0]], n)
            elif RECORD_ID.fullmatch(command) and not rest:
                out = self.record(command)
            else:
                out = [f"Unknown command: {line!r} (type help)"]
            write("\n".join(out))


# ---------------------------------------------------------------- CLI


PROGRESS_BAR = re.compile(r"\d+%\|.*\|\s*\d+/\d+")


@contextmanager
def quiet_progress_bars() -> Iterator[None]:
    """Drop third-party progress bars from stderr (they print rates and bar characters);
    any other stderr text, such as warnings, is passed through."""
    buffer = io.StringIO()
    try:
        with redirect_stderr(buffer):
            yield
    finally:
        lines = re.split(r"[\r\n]+", buffer.getvalue())
        kept = [line for line in lines if line.strip() and not PROGRESS_BAR.search(line)]
        if kept:
            print("\n".join(kept), file=sys.stderr)


def make_dense(settings: Settings, stack: ExitStack) -> DenseSearch:
    """BGE-M3 + local Qdrant, opened on first use and closed when the CLI exits."""
    from app.embeddings.bge_m3 import BGEM3Embedder
    from app.vectorstore import open_client

    print("Loading embedding model…", file=sys.stderr)
    with quiet_progress_bars():
        embedder = BGEM3Embedder(settings)
    client = stack.enter_context(open_client(settings))

    def search(question: str, schemes: list[str], k: int) -> Results:
        with quiet_progress_bars():
            vector = embedder.embed_query(question).dense
        return dense_search(client, settings.qdrant_collection, vector, schemes, k)

    return search


def load_records(
    path: Path, split: str, chunks: dict[str, dict], source: str, settings: Settings
) -> tuple[dict[str, EvalQuestion], str]:
    """Records via the validator (read once, read-only). Validation problems are reported
    but do not block: relabelling is how stale gold ids get fixed."""
    report = validate_file(
        path, split, lambda: (set(chunks), source), lambda: source_doc_ids(settings)
    )
    records: dict[str, EvalQuestion] = {}
    for r in report.records:
        records.setdefault(r.id, r)  # a duplicate id is a validator error; first one wins
    shown = path.resolve()
    shown = shown.relative_to(PROJECT_ROOT) if shown.is_relative_to(PROJECT_ROOT) else shown
    banner = (
        f"Dataset: {shown.as_posix()} ({split}) · {len(records)} record(s) loaded · validator: "
        f"{len(report.errors)} error(s), {len(report.warnings)} warning(s)"
    )
    if report.errors:
        banner += f" (details: python -m eval.dataset --split {split} --file <path>)"
    return records, banner


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # redirected output on Windows defaults to cp1252
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument(
        "--file", type=Path, help="dataset (default eval/dev.jsonl; required for test)"
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--id", help="record id, e.g. d031")
    action.add_argument("--question", help="ad-hoc question (reads no dataset file)")
    action.add_argument("--grep", metavar="REGEX", help="regex search over the current chunks")
    action.add_argument("--show", nargs="+", metavar="CHUNK_ID", help="chunks with neighbours")
    action.add_argument("-i", "--interactive", action="store_true")
    parser.add_argument("--context", type=int, default=1, help="neighbours on each side for --show")
    parser.add_argument("--k", type=int, default=15, help="candidates per scheme and retriever")
    parser.add_argument("--max", type=int, default=50, help="most grep matches shown")
    parser.add_argument("--full", action="store_true", help="show whole chunk texts")
    parser.add_argument(
        "--ranked", action="store_true", help="dev only: rank order with scores and retriever names"
    )
    args = parser.parse_args(argv)
    if args.ranked and args.split == "test":
        parser.error("--ranked is dev only: the test view never shows scores, ranks or retrievers")
    if args.k < 1 or args.max < 1 or args.context < 0:
        parser.error("--k and --max must be at least 1, --context at least 0")
    try:
        # Shared gate: path checks, then (test only) the typed confirmation, before
        # anything else is loaded or read.
        path = authorize_split(args.split, args.file)
    except ValueError as exc:
        parser.error(str(exc))
    except ConfirmationRefused as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 2

    settings = get_settings()
    try:
        chunks, source = current_chunks(settings)
    except GoldIndexError as exc:
        print(f"Cannot load the current chunk files: {exc}", file=sys.stderr)
        return 1
    records: dict[str, EvalQuestion] = {}
    banner = None
    if args.id or args.interactive:
        if not path.is_file():
            parser.error(f"{path} not found")
        records, banner = load_records(path, args.split, chunks, source, settings)

    with ExitStack() as stack:
        helper = Helper(
            chunks,
            split=args.split,
            ranked=args.ranked,
            k=args.k,
            context=args.context,
            full=args.full,
            max_matches=args.max,
            records=records,
            dense_factory=lambda: make_dense(settings, stack),
        )
        print(f"Current chunks: {source}")
        if banner:
            print(banner)
        if args.interactive:
            helper.interactive()
            return 0
        if args.id:
            out = helper.record(args.id)
        elif args.question:
            out = helper.ask(args.question)
        elif args.grep:
            out = helper.grep(args.grep)
        else:
            out = helper.show(args.show)
        print("\n".join(out), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
