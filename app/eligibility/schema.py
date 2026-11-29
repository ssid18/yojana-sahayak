"""Rule file format (`data/rules/<scheme_id>.json`).

A rule is a tree of `all` / `any` / `not` groups over two kinds of leaf:

- `Condition`: compares one answer with a value. TRUE, FALSE, or UNKNOWN if unanswered.
- `Blocked`: a point the sources leave silent, ambiguous or in conflict, or leave to the
  State. It is UNKNOWN when its `when` test applies (or always, without one) and FALSE
  otherwise, so it can hold a verdict open but never decide it.

Every leaf carries the exact passages it comes from. Whether a leaf has been reviewed by a
person is recorded outside the file (`review.py`); unreviewed leaves are UNKNOWN.
"""

from collections.abc import Iterator
from decimal import Decimal
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Discriminator, Field, Tag, model_validator

from app.eligibility.attributes import REGISTRY, Attribute

SchemeId = Literal["pm_kisan", "pmay_g", "pmay_u"]
Op = Literal["==", "!=", "<", "<=", ">", ">=", "in", "not_in"]
MAX_DEPTH = 6  # levels of a path's tree, leaves included
OPS_BY_TYPE: dict[str, frozenset[str]] = {
    "bool": frozenset({"=="}),
    "enum": frozenset({"==", "!=", "in", "not_in"}),
    "number": frozenset({"==", "!=", "<", "<=", ">", ">="}),
}


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class Source(_Model):
    doc_id: str
    page: int = Field(ge=1)  # PDF page, as in citations
    printed_page: int | None = None  # page number printed on the page, if different
    clause: str = Field(min_length=1)
    # Numbering as it appears in the PDF, outermost first: ["4.1", "(b)", "iii)"]. Empty
    # only where the passage carries no number (a table cell). Checked by source_check.py.
    markers: list[str] = []
    chunk_id: str = Field(pattern=r"^[0-9a-f]{16}$")
    quote: str = Field(min_length=15)


class Comparison(_Model):
    """`field op value`, checked against the attribute registry."""

    field: str
    op: Op
    value: Any

    @model_validator(mode="after")
    def _type_check(self) -> "Comparison":
        attribute = REGISTRY.get(self.field)
        if attribute is None:
            raise ValueError(f"unknown attribute {self.field!r}")
        if self.op not in OPS_BY_TYPE[attribute.type]:
            raise ValueError(f"{self.field}: {self.op!r} does not apply to {attribute.type}")
        if self.op in ("in", "not_in"):
            if not isinstance(self.value, list) or not self.value:
                raise ValueError(f"{self.field}: {self.op!r} needs a non-empty list")
            if len(set(map(str, self.value))) != len(self.value):
                raise ValueError(f"{self.field}: duplicate values")
            values = self.value
        else:
            values = [self.value]
        for value in values:
            attribute.parse(value)  # raises ValueError if it is not allowed
        return self

    @property
    def attribute(self) -> Attribute:
        return REGISTRY[self.field]

    def holds(self, answer: bool | Decimal | str) -> bool:
        """The comparison applied to a parsed answer."""
        if self.op in ("in", "not_in"):
            return (answer in self.value) == (self.op == "in")
        value = self.attribute.parse(self.value)
        match self.op:
            case "==":
                return answer == value
            case "!=":
                return answer != value
            case "<":
                return answer < value
            case "<=":
                return answer <= value
            case ">":
                return answer > value
            case _:
                return answer >= value


class Condition(Comparison):
    id: str = Field(pattern=r"^[A-Z]\d+$")
    text: str = Field(min_length=1)  # the row of the review table
    sources: list[Source] = Field(min_length=1)
    # How an unclear passage was read. Present = "interpreted" in the review table.
    interpretation: str | None = None


class Blocked(_Model):
    id: str = Field(pattern=r"^[A-Z]\d+$")
    blocked: Literal["silent", "ambiguous", "conflict", "state_decides", "period_ended"]
    when: Comparison | None = None  # None: always unknown
    text: str = Field(min_length=1)
    interpretation: str = Field(min_length=1)  # why the sources do not settle it
    sources: list[Source] = Field(min_length=1)


Leaf = Condition | Blocked


class Group(_Model):
    all: list["Node"] | None = None
    any: list["Node"] | None = None
    not_: "Node | None" = Field(default=None, alias="not")

    @model_validator(mode="after")
    def _exactly_one(self) -> "Group":
        present = [x for x in (self.all, self.any, self.not_) if x is not None]
        if len(present) != 1:
            raise ValueError("a group needs exactly one of all / any / not")
        if present[0] == []:
            raise ValueError("a group cannot be empty")
        return self

    @property
    def children(self) -> "list[Node]":
        if self.not_ is not None:
            return [self.not_]
        return self.all if self.all is not None else self.any  # type: ignore[return-value]


def _kind(value: Any) -> str | None:
    if isinstance(value, dict):
        if "blocked" in value:
            return "blocked"
        return "condition" if "id" in value else "group"
    return {Condition: "condition", Blocked: "blocked", Group: "group"}.get(type(value))


Node = Annotated[
    Annotated[Condition, Tag("condition")]
    | Annotated[Blocked, Tag("blocked")]
    | Annotated[Group, Tag("group")],
    Discriminator(_kind),
]
Group.model_rebuild()


def leaves(node: "Leaf | Group") -> Iterator[Leaf]:
    if isinstance(node, Group):
        for child in node.children:
            yield from leaves(child)
    else:
        yield node


def depth(node: "Leaf | Group") -> int:
    return 1 + max(map(depth, node.children)) if isinstance(node, Group) else 1


def comparison(leaf: Leaf) -> Comparison | None:
    """The leaf's test; None for a blocked leaf that always applies."""
    return leaf if isinstance(leaf, Condition) else leaf.when


class Document(_Model):
    doc_id: str
    version: int = Field(ge=1)
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


class Caveat(_Model):
    """Shown with a verdict; never affects it."""

    id: str = Field(pattern=r"^[A-Z]C\d+$")
    text: str = Field(min_length=1)
    sources: list[Source] = Field(min_length=1)


class Path(_Model):
    """One way to qualify (PMAY-U has three); each path gets its own verdict."""

    id: str = Field(pattern=r"^[a-z_]+$")
    label: str = Field(min_length=1)
    rule: Node


class RuleFile(_Model):
    scheme_id: SchemeId
    # exclusions_only: the sources say who is excluded but not who is eligible, so the
    # rules must be unable to return "eligible".
    coverage: Literal["full", "exclusions_only"]
    documents: list[Document] = Field(min_length=1)
    not_covered: list[str] = []
    common: Node | None = None  # required by every path
    paths: list[Path] = Field(min_length=1)
    caveats: list[Caveat] = []

    @model_validator(mode="after")
    def _consistent(self) -> "RuleFile":
        path_ids = [p.id for p in self.paths]
        if len(set(path_ids)) != len(path_ids):
            raise ValueError("duplicate path id")
        ids = [x.id for x in self.all_leaves()] + [c.id for c in self.caveats]
        if duplicates := sorted({i for i in ids if ids.count(i) > 1}):
            raise ValueError(f"duplicate ids: {duplicates}")
        known = {d.doc_id for d in self.documents}
        for item in [*self.all_leaves(), *self.caveats]:
            for source in item.sources:
                if source.doc_id not in known:
                    raise ValueError(f"{item.id}: {source.doc_id} is not in documents")
        for leaf in self.all_leaves():
            test = comparison(leaf)
            if test is not None and test.attribute.scheme not in (None, self.scheme_id):
                raise ValueError(f"{leaf.id}: {test.field} belongs to another scheme")
        for path in self.paths:
            tree = self.tree(path)
            if depth(tree) > MAX_DEPTH:
                raise ValueError(f"{path.id}: more than {MAX_DEPTH} levels deep")
            if self.coverage == "exclusions_only" and not _never_true(tree):
                raise ValueError(
                    f"{path.id}: exclusions_only needs a blocked leaf without `when` in the "
                    "top-level `all`"
                )
        return self

    def tree(self, path: Path) -> "Leaf | Group":
        """The path's full rule, with the common part."""
        return path.rule if self.common is None else Group(all=[self.common, path.rule])

    def all_leaves(self) -> list[Leaf]:
        """Every leaf once, in file order."""
        nodes = [*([self.common] if self.common else []), *(p.rule for p in self.paths)]
        return [leaf for node in nodes for leaf in leaves(node)]


def _never_true(tree: "Leaf | Group") -> bool:
    return (
        isinstance(tree, Group)
        and tree.all is not None
        and any(isinstance(x, Blocked) and x.when is None for x in tree.all)
    )
