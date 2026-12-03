"""Chat with the assistant in the terminal (developer CLI; no Telegram yet).

    uv run python scripts/chat.py                              # type messages; /quit to end
    uv run python scripts/chat.py --script eval/chat_smoke.txt # one message per line

Commands: /start, /reset, /cancel, /quit. A new message goes to the router (Groq); a
question about a scheme goes to the answer pipeline (Groq, local index, loaded on the first
such question). Replies to eligibility questions are read on this machine and are not sent
anywhere. Nothing is written to disk; the session is forgotten when the program ends.
"""

import argparse
import sys
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agent.answering import RagAnswerer  # noqa: E402
from app.agent.conversation import Conversation  # noqa: E402

SESSION = "local"
QUIT = ("/quit", "/exit")


def script_lines(file: Path) -> list[str]:
    """Messages from a script: one per line; blank lines and lines starting with # skipped."""
    lines = file.read_text(encoding="utf-8").splitlines()
    return [x.strip() for x in lines if x.strip() and not x.lstrip().startswith("#")]


def chat(
    conversation: Conversation,
    read: Callable[[str], str],
    write: Callable[[str], None],
) -> int:
    """Send /start, then each message read until /quit or end of input."""
    for message in conversation.handle(SESSION, "/start"):
        write(f"bot> {message}\n")
    while True:
        try:
            text = read("you> ")
        except (EOFError, KeyboardInterrupt):
            break
        if text.strip().lower() in QUIT:
            break
        if not text.strip():
            continue
        for message in conversation.handle(SESSION, text):
            write(f"bot> {message}\n")
    return 0


class LazyAnswerer:
    """Builds the answer pipeline (index, embedding model, LLM) on the first question."""

    def __init__(self, build: Callable[[], RagAnswerer]) -> None:
        self._build, self._inner = build, None

    def answer(self, question: str) -> str:
        if self._inner is None:
            self._inner = self._build()
        return self._inner.answer(question)


def rag_answerer(settings, stack: ExitStack) -> RagAnswerer:  # noqa: ANN001
    from app.embeddings.bge_m3 import BGEM3Embedder
    from app.llm.provider import GroqProvider
    from app.rag.answer import answer_question, load_notices
    from app.rag.citations import qdrant_lookup
    from app.retrieval.factory import build_retriever
    from app.vectorstore import open_client
    from ingestion.manifest import current_row, load_manifest

    print("Loading the index and the embedding model…", file=sys.stderr)
    rows = load_manifest(settings.manifest_csv)
    manifest = {d: current_row(rows, d) for d in {r.doc_id for r in rows}}
    indexed = sorted({r.scheme_id for r in manifest.values()})
    llm = GroqProvider(settings)
    client = stack.enter_context(open_client(settings))
    retriever = build_retriever(client, BGEM3Embedder(settings), settings, indexed)
    lookup = qdrant_lookup(client, settings.qdrant_collection)

    def ask(question: str):  # noqa: ANN202
        return answer_question(
            question,
            retriever=retriever,
            llm=llm,
            lookup=lookup,
            manifest=manifest,
            prompt_version=settings.llm_prompt_version,
            notices=load_notices(settings.sources_csv),  # read at answer time
        )

    return RagAnswerer(ask)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--script", type=Path, help="send the messages in this file, in order")
    parser.add_argument("--log", action="store_true", help="show the log (steps, never text)")
    args = parser.parse_args(argv)

    from app.agent.router import LLMRouter, router_settings
    from app.config import get_settings
    from app.llm.provider import GroqProvider
    from app.logging_config import configure_logging

    settings = get_settings()
    configure_logging(
        settings if args.log else settings.model_copy(update={"log_level": "WARNING"})
    )
    router = LLMRouter(GroqProvider(router_settings(settings)), settings.router_prompt_version)
    with ExitStack() as stack:
        answerer = LazyAnswerer(lambda: rag_answerer(settings, stack))
        conversation = Conversation.from_settings(settings, router=router, answerer=answerer)
        if args.script:
            messages = iter(script_lines(args.script))

            def read(prompt: str) -> str:
                text = next(messages, None)
                if text is None:
                    raise EOFError
                print(f"{prompt}{text}")
                return text

            return chat(conversation, read, print)
        return chat(conversation, input, print)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    sys.exit(main())
