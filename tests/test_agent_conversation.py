"""The chat: routing, the eligibility check through follow-up questions, limits, commands,
sessions and privacy. Fake router and answerer; the real reviewed rules."""

import logging
from collections.abc import Callable

import pytest
from structlog.testing import capture_logs

from app.agent import texts
from app.agent.answering import AnswerUnavailable
from app.agent.conversation import Conversation, TracingEnabledError, load_books, refuse_tracing
from app.agent.router import Route, RouterError
from app.agent.sessions import Session
from app.eligibility.attributes import REGISTRY
from app.eligibility.report import chat_prompt


class FakeRouter:
    """Labels "eligib..." messages as eligibility, "weather" as out of scope, else info.
    Records every message it is given."""

    def __init__(self, fail: bool = False) -> None:
        self.seen: list[str] = []
        self.fail = fail

    def route(self, message: str) -> Route:
        self.seen.append(message)
        if self.fail:
            raise RouterError("provider down")
        if "eligib" in message.lower():
            return Route.ELIGIBILITY
        return Route.OUT_OF_SCOPE if "weather" in message else Route.INFO


class FakeAnswerer:
    def __init__(self, fail: bool = False) -> None:
        self.seen: list[str] = []
        self.fail = fail

    def answer(self, question: str) -> str:
        self.seen.append(question)
        if self.fail:
            raise AnswerUnavailable("down")
        return "ANSWER [1]"


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture(scope="module")
def books():  # noqa: ANN201
    return load_books()


@pytest.fixture
def make(books) -> Callable[..., Conversation]:  # noqa: ANN001
    def build(**kwargs) -> Conversation:  # noqa: ANN003
        kwargs.setdefault("router", FakeRouter())
        kwargs.setdefault("answerer", FakeAnswerer())
        kwargs.setdefault("max_questions", 20)
        kwargs.setdefault("idle_minutes", 30)
        return Conversation(books=books, **kwargs)

    return build


def asked(message: str) -> str | None:
    """The attribute a bot message asks about."""
    return next((n for n, a in REGISTRY.items() if message == chat_prompt(a)), None)


def talk(
    chat: Conversation, opening: str, replies: dict[str, str], sid: str = "s"
) -> tuple[list[str], list[str]]:
    """Open with a message, then answer each question from `replies` ("skip" if missing).
    Returns the last bot messages and the attributes asked, in order."""
    out, names = chat.handle(sid, opening), []
    for _ in range(40):
        name = asked(out[-1])
        if name is None:
            return out, names
        names.append(name)
        out = chat.handle(sid, replies.get(name, "skip"))
    raise AssertionError("the check did not end")


KISAN = {  # a family that is likely eligible, as typed in a chat
    "pm_kisan.owns_cultivable_land": "y",
    "pm_kisan.name_in_land_records": "yes",
    "pm_kisan.land_acquired": "1",
    "pm_kisan.institutional_land": "n",
    "pm_kisan.constitutional_post": "n",
    "pm_kisan.political_office": "no",
    "pm_kisan.serving_govt_employee": "1",
    "pm_kisan.retired_govt_employee": "1",
    "pm_kisan.govt_pension_inr": "0",
    "pm_kisan.other_pension_inr": "Rs 4,321",
    "pm_kisan.income_tax_last_ay": "n",
    "pm_kisan.practising_professional": "1",
    "pm_kisan.nri": "1",
}


# ---------------------------------------------------------------- routing


def test_questions_about_a_scheme_go_to_the_answer_pipeline(make) -> None:
    router, answerer = FakeRouter(), FakeAnswerer()
    chat = make(router=router, answerer=answerer)
    assert chat.handle("s", "What does PMAY-U give?") == ["ANSWER [1]"]
    assert router.seen == answerer.seen == ["What does PMAY-U give?"]
    assert chat.open_sessions == 0  # nothing kept outside a check


def test_out_of_scope_gets_the_fixed_refusal(make) -> None:
    answerer = FakeAnswerer()
    chat = make(answerer=answerer)
    assert chat.handle("s", "what is the weather today") == [texts.OUT_OF_SCOPE]
    assert answerer.seen == []


@pytest.mark.parametrize("which", ["router", "answerer"])
def test_provider_failure_says_so(make, which: str) -> None:
    chat = make(**{which: FakeRouter(fail=True) if which == "router" else FakeAnswerer(fail=True)})
    assert chat.handle("s", "What does PMAY-U give?") == [texts.UNAVAILABLE]


def test_a_check_works_while_the_router_is_down(make) -> None:
    router = FakeRouter()
    chat = make(router=router)
    chat.handle("s", "Am I eligible for PM-KISAN?")
    router.fail = True
    out, names = talk(chat, "y", KISAN)
    assert names and "PM-KISAN: LIKELY ELIGIBLE" in out[-1]


@pytest.mark.parametrize("message", ["2", "yes", "N", "Rs 2,500", "3 lakh", "skip", "4321"])
def test_a_bare_reply_outside_a_check_is_not_sent_to_the_router(make, message: str) -> None:
    router = FakeRouter()
    chat = make(router=router)
    assert chat.handle("s", message) == [texts.START]
    assert router.seen == []


# ---------------------------------------------------------------- choosing the scheme


def test_a_named_scheme_starts_with_its_first_question(make) -> None:
    chat = make()
    out = chat.handle("s", "Am I eligible for PM-KISAN?")
    assert out[0] == texts.intro("pm_kisan")
    assert 'Here "family" means husband, wife and minor children.' in out[0]
    assert asked(out[1]) == "pm_kisan.owns_cultivable_land"
    out = chat.handle("s", "y")  # the intro comes once only
    assert len(out) == 1 and asked(out[0]) == "pm_kisan.name_in_land_records"


def test_pmay_g_intro_has_no_definition(make) -> None:
    out = make().handle("s", "Am I eligible for PMAY-G?")
    assert out[0] == texts.intro("pmay_g") and "means" not in out[0]


@pytest.mark.parametrize(
    ("message", "question", "reply", "scheme"),
    [
        ("Am I eligible?", texts.WHICH_SCHEME, "2", "pmay_u"),
        ("Am I eligible for PM Awas Yojana?", texts.WHICH_PMAY, "2", "pmay_g"),
        ("am i eligible for pm kisaan", texts.WHICH_SCHEME, "PM-KISAN", "pm_kisan"),
        ("Am I eligible for PM-KISAN or PMAY-G?", texts.WHICH_SCHEME, "3", "pmay_g"),
    ],
)
def test_the_scheme_question_when_the_scheme_is_unclear(
    make, message: str, question: str, reply: str, scheme: str
) -> None:
    chat = make()
    out = chat.handle("s", message)
    assert out == [texts.scheme_question(_options(question), question == texts.WHICH_PMAY)]
    out = chat.handle("s", reply)
    assert out[0] == texts.intro(scheme) and REGISTRY[asked(out[1])].scheme in (scheme, None)


def _options(question: str) -> dict[str, str]:
    return texts.PMAY_OPTIONS if question == texts.WHICH_PMAY else texts.SCHEME_OPTIONS


def test_n1_and_n2_wording() -> None:
    assert texts.scheme_question(texts.SCHEME_OPTIONS, False) == (
        "Which scheme should I check?\n  1. PM-KISAN\n  2. PMAY-U 2.0 (urban housing)\n"
        "  3. PMAY-G (rural housing)"
    )
    assert texts.scheme_question(texts.PMAY_OPTIONS, True) == (
        "PM Awas Yojana has an urban and a rural scheme. Which one?\n"
        "  1. PMAY-U 2.0 (urban)\n  2. PMAY-G (rural)"
    )


@pytest.mark.parametrize("reply", ["the housing one", "0", "4", "PM-JAY", "PM-KISAN or PMAY-G"])
def test_an_unusable_scheme_reply_is_asked_again(make, reply: str) -> None:
    chat = make()
    first = chat.handle("s", "Am I eligible?")
    out = chat.handle("s", reply)
    assert out == [f"Please type a number from 1 to 3. {texts.STOP_HINT}", first[0]]


def test_a_scheme_without_rules(make) -> None:
    chat = make()
    assert chat.handle("s", "Am I eligible for PM-JAY?") == [texts.NO_RULES]
    assert chat.open_sessions == 0


# ---------------------------------------------------------------- the check


def test_a_full_check_to_likely_eligible(make) -> None:
    out, names = talk(make(), "Am I eligible for PM-KISAN?", KISAN)
    assert len(out) == 1 and out[0].startswith("PM-KISAN\nSource notice: This document is dated")
    assert "PM-KISAN: LIKELY ELIGIBLE" in out[0]
    assert out[0].rstrip().endswith("Confirm on the official portal.")
    assert len(names) == len(set(names)) == 13
    assert "=" * 20 not in out[0] and "pm_kisan." not in out[0]


def test_a_check_ending_not_eligible_shows_the_deciding_rule(make) -> None:
    out, _ = talk(
        make(), "Am I eligible for PM-KISAN?", {**KISAN, "pm_kisan.income_tax_last_ay": "y"}
    )
    assert "PM-KISAN: LIKELY NOT ELIGIBLE" in out[0] and "K14" in out[0]
    assert "cl. 4.1(b)(v) (p.3)" in out[0]


def test_skip_everything_ends_unknown(make) -> None:
    out, names = talk(make(), "Am I eligible for PMAY-G?", {})
    assert "LIKELY EXCLUDED" not in out[0] and "UNKNOWN" in out[0]
    assert "the person cannot say" in out[0] and len(names) == len(set(names))


@pytest.mark.parametrize("scheme", ["pm_kisan", "pmay_u", "pmay_g"])
def test_each_check_is_on_its_own(make, scheme: str) -> None:
    chat = make()
    talk(chat, f"Am I eligible for {scheme.replace('_', '-')}?", {})
    out = chat.handle("s", f"Am I eligible for {scheme.replace('_', '-')}?")
    assert out[0] == texts.intro(scheme)  # starts again: earlier answers are gone


def test_an_unusable_reply_gets_the_hint_and_the_question_again(make) -> None:
    router = FakeRouter()
    chat = make(router=router)
    first = chat.handle("s", "Am I eligible for PM-KISAN?")
    out = chat.handle("s", "What documents do I need?")
    assert out == [f"Please type y or n. {texts.STOP_HINT}", first[1]]
    assert router.seen == ["Am I eligible for PM-KISAN?"]  # the reply did not reach it


def test_a_part_larger_than_its_total_is_refused(make) -> None:
    chat = make()
    out = chat.handle("s", "Am I eligible for PMAY-G?")
    for _ in range(20):
        name = asked(out[-1])
        if name == "pmay_g.rooms_main":
            break
        by_type = {"bool": "n", "enum": "1", "number": "0"}
        out = chat.handle("s", "4" if name == "pmay_g.rooms_all" else by_type[REGISTRY[name].type])
    assert name == "pmay_g.rooms_main"
    out = chat.handle("s", "5")
    assert "cannot be more than" in out[0] and asked(out[1]) == "pmay_g.rooms_main"


# ---------------------------------------------------------------- the limit


def test_the_limit_counts_repeats_and_gives_the_result_so_far(make) -> None:
    chat = make(max_questions=20)
    out = chat.handle("s", "Am I eligible for PM-KISAN?")  # question 1
    for _ in range(19):  # questions 2-20: the same question again
        out = chat.handle("s", "maybe")
        assert asked(out[-1]) == "pm_kisan.owns_cultivable_land"
    out = chat.handle("s", "maybe")
    assert out[1] == f"{texts.LIMIT} {texts.RESULT_SO_FAR}"
    assert "PM-KISAN: UNKNOWN" in out[2] and "Does your family own cultivable land?" in out[2]
    assert "pm_kisan." not in out[2]  # no attribute names in the chat
    assert chat.open_sessions == 0


def test_the_scheme_question_counts_towards_the_limit(make) -> None:
    chat = make(max_questions=2)
    chat.handle("s", "Am I eligible?")  # 1
    chat.handle("s", "2")  # PMAY-U, its first question is 2
    out = chat.handle("s", "skip")
    assert out == [f"{texts.LIMIT} {texts.RESULT_SO_FAR}", out[1]] and "PMAY-U" in out[1]


def test_the_limit_at_the_scheme_question(make) -> None:
    chat = make(max_questions=1)
    chat.handle("s", "Am I eligible?")
    assert chat.handle("s", "no idea") == [
        f"Please type a number from 1 to 3. {texts.STOP_HINT}",
        texts.LIMIT,
    ]


# ---------------------------------------------------------------- commands and sessions


def test_cancel_shows_the_result_so_far_and_ends_the_check(make) -> None:
    chat = make()
    chat.handle("s", "Am I eligible for PM-KISAN?")
    chat.handle("s", "y")
    out = chat.handle("s", "/cancel")
    assert len(out) == 1 and "PM-KISAN: UNKNOWN" in out[0]
    assert "Does your family own cultivable land?" not in out[0]  # answered: not open
    assert "Is the name of someone in your family entered" in out[0]
    assert chat.open_sessions == 0
    assert chat.handle("s", "/cancel") == [texts.START]  # nothing to cancel


def test_cancel_at_the_scheme_question(make) -> None:
    chat = make()
    chat.handle("s", "Am I eligible?")
    assert chat.handle("s", "/cancel") == [texts.START] and chat.open_sessions == 0


def test_reset_forgets_the_check(make) -> None:
    chat = make()
    chat.handle("s", "Am I eligible for PM-KISAN?")
    chat.handle("s", "y")
    assert chat.handle("s", "/reset") == [texts.RESET] and chat.open_sessions == 0
    assert chat.handle("s", "y") == [texts.START]  # a bare reply again, not an answer


def test_start_during_a_check_shows_the_question_again(make) -> None:
    chat = make()
    first = chat.handle("s", "Am I eligible for PM-KISAN?")
    assert chat.handle("s", "/start") == [texts.START, first[1]]
    out, _ = talk(chat, "y", KISAN)
    assert "LIKELY ELIGIBLE" in out[0]


def test_sessions_expire_after_the_idle_time(make) -> None:
    clock = Clock()
    router = FakeRouter()
    chat = make(router=router, clock=clock, idle_minutes=30)
    chat.handle("s", "Am I eligible for PM-KISAN?")
    clock.now = 29 * 60
    assert asked(chat.handle("s", "y")[-1]) == "pm_kisan.name_in_land_records"
    clock.now += 29 * 60  # counted from the last message, not the first
    assert chat.open_sessions == 1
    clock.now += 60  # 30 minutes after the last message
    assert chat.handle("s", "y") == [texts.START] and len(router.seen) == 1
    assert chat.open_sessions == 0


def test_sessions_are_separate(make) -> None:
    chat = make()
    chat.handle("a", "Am I eligible for PM-KISAN?")
    chat.handle("b", "Am I eligible for PMAY-G?")
    assert asked(chat.handle("a", "y")[-1]).startswith("pm_kisan.")
    assert asked(chat.handle("b", "1")[-1]).startswith("pmay_g.")
    assert chat.open_sessions == 2


# ---------------------------------------------------------------- privacy


def test_replies_never_reach_the_router_the_answerer_or_the_log(make, caplog) -> None:
    router, answerer = FakeRouter(), FakeAnswerer()
    chat = make(router=router, answerer=answerer)
    caplog.set_level(logging.DEBUG)
    with capture_logs() as events:
        out, names = talk(chat, "Am I eligible for PM-KISAN?", KISAN)
        chat.handle("s", "What does PM-KISAN give?")
    assert "pm_kisan.other_pension_inr" in names and "LIKELY ELIGIBLE" in out[0]
    assert router.seen == ["Am I eligible for PM-KISAN?", "What does PM-KISAN give?"]
    assert answerer.seen == ["What does PM-KISAN give?"]
    logged = repr(events) + caplog.text
    assert "4321" not in logged and "4,321" not in logged and "eligible" not in logged.lower()
    assert all(
        set(e) <= {"event", "log_level", "steps", "scheme", "questions", "checking"} for e in events
    )
    assert "4321" not in out[0] and "4,321" not in out[0]


def test_a_session_does_not_show_its_answers() -> None:
    session = Session(scheme="pm_kisan", answers={"pm_kisan.other_pension_inr": 4321})
    assert "4321" not in repr(session) and "answers=1" in repr(session)


@pytest.mark.parametrize("variable", ["LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"])
def test_tracing_is_refused(make, monkeypatch, variable: str) -> None:
    monkeypatch.setenv(variable, "true")
    with pytest.raises(TracingEnabledError, match=variable):
        make()
    refuse_tracing({variable: "false"})  # off is fine


def test_the_graph_keeps_no_state(make) -> None:
    assert make()._graph.checkpointer is None
