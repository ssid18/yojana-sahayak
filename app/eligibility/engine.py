"""Three-valued (Kleene) evaluation of a rule file against a person's answers.

A leaf is UNKNOWN if its answer is missing, if it has not been reviewed, or if it is a
blocked leaf that applies. `all` is FALSE if any child is FALSE, otherwise UNKNOWN if any
child is UNKNOWN; `any` is the mirror image; `not` keeps UNKNOWN. So a definite verdict
never depends on anything unknown, and answering more questions cannot reverse it.

Answers: a missing key means "not asked yet"; None means "asked, the person cannot say".
Both leave the leaf UNKNOWN, but only the first is asked for again. Results carry no
answer values, and nothing here logs or stores them.
"""

from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from itertools import combinations
from typing import Any

from app.eligibility.attributes import REGISTRY, Attribute, Value
from app.eligibility.schema import (
    Blocked,
    Caveat,
    Comparison,
    Condition,
    Group,
    Leaf,
    Path,
    RuleFile,
    Source,
    comparison,
    leaves,
)

CLOSING = "This is not an official decision. Confirm on the official portal."


class Tri(Enum):
    TRUE = "yes"
    FALSE = "no"
    UNKNOWN = "unknown"

    def __bool__(self) -> bool:
        raise TypeError("Tri has three values; compare with `is`")


def tri(value: bool) -> Tri:
    return Tri.TRUE if value else Tri.FALSE


def all_of(values: Iterable[Tri]) -> Tri:
    seen = set(values)
    if Tri.FALSE in seen:
        return Tri.FALSE
    return Tri.UNKNOWN if Tri.UNKNOWN in seen else Tri.TRUE


def any_of(values: Iterable[Tri]) -> Tri:
    seen = set(values)
    if Tri.TRUE in seen:
        return Tri.TRUE
    return Tri.UNKNOWN if Tri.UNKNOWN in seen else Tri.FALSE


def not_(value: Tri) -> Tri:
    return {Tri.TRUE: Tri.FALSE, Tri.FALSE: Tri.TRUE}.get(value, Tri.UNKNOWN)


class AnswerError(ValueError):
    """An answer names an unknown attribute or has a value it cannot take."""


class Verdict(Enum):
    LIKELY_ELIGIBLE = "likely eligible"
    LIKELY_NOT_ELIGIBLE = "likely not eligible"
    UNKNOWN = "unknown"


class Why(Enum):
    """Why a leaf is UNKNOWN."""

    NOT_ANSWERED = "not answered yet"
    CANNOT_SAY = "the person cannot say"
    UNSETTLED = "the sources do not settle this"
    UNREVIEWED = "the rule has not been reviewed"


class Outcome(Enum):
    """What a leaf means for the person, whichever way its rule is written."""

    MET = "met"  # a requirement is satisfied, or an exclusion does not apply
    NOT_MET = "not met"
    OPEN = "unknown"
    NOT_APPLICABLE = "does not apply"  # a blocked leaf whose case this is not


@dataclass(frozen=True)
class LeafResult:
    id: str
    text: str
    value: Tri
    outcome: Outcome
    why: Why | None  # set only if value is UNKNOWN
    note: str | None  # blocked leaves and interpreted conditions
    sources: tuple[Source, ...]


@dataclass(frozen=True)
class PathResult:
    path_id: str
    label: str
    verdict: Verdict
    ask: tuple[str, ...]  # unanswered attributes that could still change the verdict
    # exclusions_only: every listed exclusion is known not to apply. Not "eligible".
    no_exclusion_applies: bool
    deciding: tuple[str, ...]  # "likely not eligible": the leaves that decide it
    holding_open: tuple[str, ...]  # "unknown": the leaves that keep it open
    leaves: tuple[LeafResult, ...]


@dataclass(frozen=True)
class Assessment:
    scheme_id: str
    paths: tuple[PathResult, ...]
    notices: tuple[str, ...]
    caveats: tuple[Caveat, ...]
    not_covered: tuple[str, ...]
    closing: str = CLOSING


def parse_answers(rules: RuleFile, answers: Mapping[str, Any]) -> dict[str, Value | None]:
    """Answers in their canonical types. AnswerError messages never contain a value."""
    parsed: dict[str, Value | None] = {}
    for name, value in answers.items():
        attribute = REGISTRY.get(name)
        if attribute is None or attribute.scheme not in (None, rules.scheme_id):
            raise AnswerError(f"{name}: not an attribute of {rules.scheme_id}")
        try:
            parsed[name] = None if value is None else attribute.parse(value)
        except ValueError as exc:
            raise AnswerError(str(exc)) from None
    for name, value in parsed.items():
        bound = REGISTRY[name].at_most
        limit = parsed.get(bound) if bound else None
        if value is not None and limit is not None and value > limit:
            raise AnswerError(f"{name}: cannot be more than {bound}")
    return parsed


def assess(
    rules: RuleFile,
    answers: Mapping[str, Any],
    *,
    reviewed: Collection[str],
    notices: Iterable[str] = (),
) -> Assessment:
    """Verdict per path. `reviewed`: ids of the leaves a person has approved."""
    known = parse_answers(rules, answers)
    return Assessment(
        scheme_id=rules.scheme_id,
        paths=tuple(_Evaluation(rules, p, known, reviewed).result() for p in rules.paths),
        notices=tuple(notices),
        caveats=tuple(rules.caveats),
        not_covered=tuple(rules.not_covered),
    )


class _Evaluation:
    """One path, one set of answers."""

    def __init__(
        self,
        rules: RuleFile,
        path: Path,
        answers: Mapping[str, Value | None],
        reviewed: Collection[str],
    ) -> None:
        self.path, self.answers, self.reviewed = path, answers, reviewed
        self.tree = rules.tree(path)
        self.exclusions_only = rules.coverage == "exclusions_only"

    # ------------------------------------------------------------ values

    def test(self, test: Comparison) -> Tri:
        answer = self.answers.get(test.field)
        if answer is not None:
            return tri(test.holds(answer))
        bound = test.attribute.at_most
        return _bounded(test, self.answers.get(bound) if bound else None)

    def leaf(self, leaf: Leaf) -> Tri:
        if leaf.id not in self.reviewed:
            return Tri.UNKNOWN
        if isinstance(leaf, Condition):
            return self.test(leaf)
        return _held_open(Tri.TRUE if leaf.when is None else self.test(leaf.when))

    def value(self, node: Leaf | Group, *, included: bool = False) -> Tri:
        """`included`: pretend the criteria no source gives (blocked leaves without `when`)
        are met, to ask whether only the listed exclusions are left."""
        if not isinstance(node, Group):
            return Tri.TRUE if included and _always_blocked(node) else self.leaf(node)
        if node.not_ is not None:
            return not_(self.value(node.not_, included=included))
        join = all_of if node.all is not None else any_of
        return join([self.value(c, included=included) for c in node.children])

    # ------------------------------------------------------------ result

    def result(self) -> PathResult:
        value = self.value(self.tree)
        return PathResult(
            path_id=self.path.id,
            label=self.path.label,
            verdict={
                Tri.TRUE: Verdict.LIKELY_ELIGIBLE,
                Tri.FALSE: Verdict.LIKELY_NOT_ELIGIBLE,
                Tri.UNKNOWN: Verdict.UNKNOWN,
            }[value],
            ask=self.ask() if value is Tri.UNKNOWN else (),
            no_exclusion_applies=(
                self.exclusions_only and self.value(self.tree, included=True) is Tri.TRUE
            ),
            deciding=self.behind(self.tree, Tri.FALSE) if value is Tri.FALSE else (),
            holding_open=self.behind(self.tree, Tri.UNKNOWN) if value is Tri.UNKNOWN else (),
            leaves=tuple(self.leaf_result(x, wanted) for x, wanted in _signed(self.tree)),
        )

    def leaf_result(self, leaf: Leaf, wanted: Tri) -> LeafResult:
        """`wanted`: the value that counts in the person's favour."""
        value = self.leaf(leaf)
        if value is Tri.UNKNOWN:
            outcome = Outcome.OPEN
        elif isinstance(leaf, Blocked):
            outcome = Outcome.NOT_APPLICABLE
        else:
            outcome = Outcome.MET if value is wanted else Outcome.NOT_MET
        return LeafResult(
            id=leaf.id,
            text=leaf.text,
            value=value,
            outcome=outcome,
            why=self.why(leaf) if value is Tri.UNKNOWN else None,
            note=leaf.interpretation,
            sources=tuple(leaf.sources),
        )

    def why(self, leaf: Leaf) -> Why:
        if leaf.id not in self.reviewed:
            return Why.UNREVIEWED
        test = comparison(leaf)
        if test is None or self.test(test) is not Tri.UNKNOWN:
            return Why.UNSETTLED
        return Why.CANNOT_SAY if test.field in self.answers else Why.NOT_ANSWERED

    def behind(self, node: Leaf | Group, value: Tri) -> tuple[str, ...]:
        """The leaves that give `node` the value it has."""
        if not isinstance(node, Group):
            return (node.id,)
        if node.not_ is not None:
            return self.behind(node.not_, not_(value))
        return tuple(
            leaf_id
            for child in node.children
            if self.value(child) is value
            for leaf_id in self.behind(child, value)
        )

    # ------------------------------------------------------------ follow-up questions

    def ask(self) -> tuple[str, ...]:
        """Unanswered attributes whose answer could still change the verdict, in rule order,
        a total before its part (exclusions_only: or settle whether any listed exclusion
        applies).

        An attribute is left out only if its possible answers, and leaving it unanswered,
        all lead to the same outcome, whatever the other unanswered attributes turn out to
        be.
        """
        tests = [t for t in map(comparison, leaves(self.tree)) if t is not None]
        fields = dict.fromkeys(t.field for t in tests if t.field not in self.answers)
        asked = [f for f in fields if self.matters(f, tests)]
        with_totals = [(REGISTRY[f].at_most, f) for f in asked]
        return tuple(dict.fromkeys(x for pair in with_totals for x in pair if x in asked))

    def matters(self, field: str, tests: list[Comparison]) -> bool:
        own = [t for t in tests if t.field == field]
        # One answer of each kind is enough: those no test tells apart behave the same.
        kinds = {tuple(t.holds(v) for t in own): v for v in self.samples(REGISTRY[field], own)}
        # None (unanswered) is compared too: if every answer gives the same definite
        # verdict, an answer is still needed to reach it.
        return any(
            first is not second
            for a, b in combinations([*kinds.values(), None], 2)
            for first, second in self.pairs(self.tree, field, a, b)
        )

    def samples(self, attribute: Attribute, tests: list[Comparison]) -> list[Value]:
        """Answers covering every outcome the attribute's tests can tell apart."""
        if attribute.type == "bool":
            return [True, False]
        if attribute.type == "enum":
            return list(attribute.values)
        cuts = sorted({attribute.parse(t.value) for t in tests})
        between = [(a + b) / 2 for a, b in zip(cuts, cuts[1:], strict=False)]
        values = {*cuts, *between, *(c - 1 for c in cuts), *(c + 1 for c in cuts)}
        limit = self.answers.get(attribute.at_most) if attribute.at_most else None
        return sorted(v for v in values if v >= 0 and (limit is None or v <= limit))

    def pairs(
        self, node: Leaf | Group, field: str, a: Value | None, b: Value | None
    ) -> set[tuple[Tri, Tri]]:
        """Values `node` can have with `field` answered `a` and with it answered `b` (None:
        unanswered), the other unanswered attributes being anything, but the same in both
        cases."""
        if isinstance(node, Group):
            children = [self.pairs(c, field, a, b) for c in node.children]
            if node.not_ is not None:
                return {(not_(x), not_(y)) for x, y in children[0]}
            join = all_of if node.all is not None else any_of
            result = children[0]
            for child in children[1:]:
                result = {(join((x, p)), join((y, q))) for x, y in result for p, q in child}
            return result
        if self.exclusions_only and _always_blocked(node):
            return {(Tri.TRUE, Tri.TRUE)}
        test = comparison(node)
        if node.id not in self.reviewed or test is None:
            value = self.leaf(node)
            return {(value, value)}
        if test.field == field:
            values = [tuple(self.test(test) if x is None else tri(test.holds(x)) for x in (a, b))]
        elif (now := self.test(test)) is Tri.UNKNOWN and test.field not in self.answers:
            values = [(Tri.TRUE, Tri.TRUE), (Tri.FALSE, Tri.FALSE)]
        else:
            values = [(now, now)]
        if isinstance(node, Blocked):
            values = [(_held_open(x), _held_open(y)) for x, y in values]
        return set(values)


def _signed(node: Leaf | Group, wanted: Tri = Tri.TRUE) -> Iterator[tuple[Leaf, Tri]]:
    """Every leaf with the value that helps the tree to be TRUE."""
    if not isinstance(node, Group):
        yield node, wanted
        return
    for child in node.children:
        yield from _signed(child, not_(wanted) if node.not_ is not None else wanted)


def _always_blocked(leaf: Leaf) -> bool:
    return isinstance(leaf, Blocked) and leaf.when is None


def _held_open(applies: Tri) -> Tri:
    """A blocked leaf's value: it can never be TRUE."""
    return Tri.FALSE if applies is Tri.FALSE else Tri.UNKNOWN


def _bounded(test: Comparison, limit: Value | None) -> Tri:
    """The test's value for an unanswered number known not to exceed `limit`."""
    if not isinstance(limit, Decimal):
        return Tri.UNKNOWN
    value = test.attribute.parse(test.value)
    if (test.op == ">=" and limit < value) or (test.op == ">" and limit <= value):
        return Tri.FALSE
    if (test.op == "<=" and limit <= value) or (test.op == "<" and limit < value):
        return Tri.TRUE
    return Tri.UNKNOWN
