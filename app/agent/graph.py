"""The conversation graph (LangGraph): one pass per incoming message.

    message ─► command (/start, /reset, /cancel) ─────────────────────► reply
            ─► a question is pending ─► read the reply (code) ─► ask ─► reply
            ─► route (LLM label) ─► info         ─► answer pipeline ──► reply
                                 ─► eligibility  ─► pick the scheme ─► ask
                                 ─► out of scope ─► fixed refusal

`ask` runs the eligibility engine: the next question that could still change the result,
or the result. Replies to questions are read by code and never reach the router. The
session is passed in and returned; the graph keeps no state of its own (no checkpointer).
"""

import operator
import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agent import texts
from app.agent.answering import Answerer, AnswerUnavailable
from app.agent.router import Route, Router, RouterError
from app.agent.sessions import SCHEME, Session
from app.eligibility.attributes import REGISTRY
from app.eligibility.loader import RuleBook
from app.eligibility.report import CANNOT_SAY, chat_prompt, next_question, read_reply, render
from app.retrieval.schemes import detect_schemes

# A message like a reply to a question ("2", "yes", "Rs 2,500", "skip"). Outside a check
# (e.g. after the session expired) it is not sent to the router: it may be an answer.
_BARE_REPLY = re.compile(
    r"(?:₹|rs\.?|inr)?\s*[\d.,]+\s*(?:lakhs?|lacs?|crores?|cr)?|y|yes|n|no", re.IGNORECASE
)


class Turn(TypedDict, total=False):
    text: str
    session: Session
    hint: str | None  # why the last reply could not be used
    reshow: bool  # show the pending question again (after /start during a check)
    forget: bool  # drop the session (/reset)
    route: str
    out: Annotated[list[str], operator.add]  # messages to send, in order
    steps: Annotated[list[str], operator.add]  # node names, for the log (no text)


def bare_reply(text: str) -> bool:
    text = text.strip()
    return text.lower() in CANNOT_SAY or _BARE_REPLY.fullmatch(text) is not None


def build_graph(
    router: Router,
    answerer: Answerer,
    books: Mapping[str, RuleBook],
    max_questions: int,
) -> Any:
    def entry(state: Turn) -> str:
        text = state["text"].strip()
        if text.startswith("/"):
            return "command"
        if state["session"].checking:
            return "reply"
        return "help" if bare_reply(text) else "route"

    # ------------------------------------------------------------ commands

    def command(state: Turn) -> Turn:
        session = state["session"]
        word = state["text"].strip().split()[0].lower()
        if word == "/reset":
            return {"session": Session(), "forget": True, "out": [texts.RESET], "steps": [word]}
        if word == "/cancel":
            if session.scheme is None:  # no check, or still at the scheme question
                return {"session": Session(), "out": [texts.START], "steps": [word]}
            book = books[session.scheme]
            result, _ = next_question(book, session.answers)
            text = render(result, book.rules, banner=False, names=False)
            return {"session": Session(), "out": [text], "steps": [word]}
        # /start, /help and anything else: what the bot does; then the pending question
        return {"out": [texts.START], "reshow": session.checking, "steps": ["/start"]}

    def after_command(state: Turn) -> str:
        return "ask" if state.get("reshow") else END

    def help_(state: Turn) -> Turn:
        return {"out": [texts.START], "steps": ["help"]}

    # ------------------------------------------------------------ replies to questions

    def reply(state: Turn) -> Turn:
        session, text = state["session"], state["text"]
        if session.pending == SCHEME:
            chosen = _choose(text, session.options)
            if chosen is None:
                hint = f"Please type a number from 1 to {len(session.options)}."
                return {"hint": hint, "steps": ["reply:unusable"]}
            new = Session(scheme=chosen, questions=session.questions, pending=None)
            return {"session": new, "steps": ["reply:scheme"]}
        name = session.pending
        book = books[session.scheme]
        try:
            value = read_reply(book.rules, name, session.answers, text)
        except ValueError as exc:  # the message never contains the reply
            return {"hint": str(exc), "steps": ["reply:unusable"]}
        answers = MappingProxyType({**session.answers, name: value})
        new = Session(scheme=session.scheme, answers=answers, questions=session.questions)
        return {"session": new, "steps": ["reply:answer"]}

    # ------------------------------------------------------------ new messages

    def route(state: Turn) -> Turn:
        try:
            label = router.route(state["text"]).value
        except RouterError:
            label = "unavailable"
        return {"route": label, "steps": [f"route:{label}"]}

    def after_route(state: Turn) -> str:
        return {
            Route.INFO.value: "info",
            Route.ELIGIBILITY.value: "eligibility",
            Route.OUT_OF_SCOPE.value: "refuse",
        }.get(state["route"], "unavailable")

    def info(state: Turn) -> Turn:
        try:
            return {"out": [answerer.answer(state["text"])], "steps": ["info"]}
        except AnswerUnavailable:
            return {"out": [texts.UNAVAILABLE], "steps": ["info:unavailable"]}

    def refuse(state: Turn) -> Turn:
        return {"out": [texts.OUT_OF_SCOPE], "steps": ["refuse"]}

    def unavailable(state: Turn) -> Turn:
        return {"out": [texts.UNAVAILABLE], "steps": ["unavailable"]}

    def eligibility(state: Turn) -> Turn:
        named = detect_schemes(state["text"])
        covered = [s for s in named if s in books]
        if len(covered) == 1:
            return {"session": Session(scheme=covered[0]), "steps": ["eligibility"]}
        if named and not covered:  # only schemes without rules, e.g. PM-JAY
            return {"out": [texts.NO_RULES], "steps": ["eligibility:no_rules"]}
        pmay = set(covered) == set(texts.PMAY_OPTIONS)
        options = tuple(texts.PMAY_OPTIONS if pmay else texts.SCHEME_OPTIONS)
        return {"session": Session(options=options), "steps": ["eligibility:which"]}

    def after_eligibility(state: Turn) -> str:
        session = state.get("session")
        return "ask" if session.scheme or session.options else END

    # ------------------------------------------------------------ the check

    def ask(state: Turn) -> Turn:
        session, hint = state["session"], state.get("hint")
        out = [f"{hint} {texts.STOP_HINT}"] if hint else []
        if session.scheme is None:  # the scheme question
            if session.questions >= max_questions:
                return {"session": Session(), "out": [*out, texts.LIMIT], "steps": ["limit"]}
            pmay = session.options == tuple(texts.PMAY_OPTIONS)
            labels = {
                s: (texts.PMAY_OPTIONS if pmay else texts.SCHEME_OPTIONS)[s]
                for s in session.options
            }
            new = Session(options=session.options, pending=SCHEME, questions=session.questions + 1)
            out.append(texts.scheme_question(labels, pmay))
            return {"session": new, "out": out, "steps": ["ask:scheme"]}

        book = books[session.scheme]
        result, name = next_question(book, session.answers)
        if name is None:
            text = render(result, book.rules, banner=False, names=False)
            return {"session": Session(), "out": [*out, text], "steps": ["result"]}
        if session.questions >= max_questions:
            text = render(result, book.rules, banner=False, names=False)
            head = f"{texts.LIMIT} {texts.RESULT_SO_FAR}"
            return {"session": Session(), "out": [*out, head, text], "steps": ["limit"]}
        if not session.answers and session.pending != name:
            out.append(texts.intro(session.scheme))  # first question of the check
        out.append(chat_prompt(REGISTRY[name]))
        new = Session(
            scheme=session.scheme,
            answers=session.answers,
            pending=name,
            questions=session.questions + 1,
        )
        return {"session": new, "out": out, "steps": ["ask"]}

    graph = StateGraph(Turn)
    for name, node in (
        ("command", command),
        ("help", help_),
        ("reply", reply),
        ("route", route),
        ("info", info),
        ("refuse", refuse),
        ("unavailable", unavailable),
        ("eligibility", eligibility),
        ("ask", ask),
    ):
        graph.add_node(name, node)
    graph.add_conditional_edges(START, entry, ["command", "reply", "route", "help"])
    graph.add_conditional_edges("command", after_command, ["ask", END])
    graph.add_conditional_edges(
        "route", after_route, ["info", "eligibility", "refuse", "unavailable"]
    )
    graph.add_conditional_edges("eligibility", after_eligibility, ["ask", END])
    graph.add_edge("reply", "ask")
    for name in ("help", "info", "refuse", "unavailable", "ask"):
        graph.add_edge(name, END)
    return graph.compile()


def _choose(text: str, options: tuple[str, ...]) -> str | None:
    """The scheme picked at the scheme question: its number, or its name."""
    text = text.strip()
    if text.isdecimal() and 1 <= int(text) <= len(options):
        return options[int(text) - 1]
    named = [s for s in detect_schemes(text) if s in options]
    return named[0] if len(named) == 1 else None
