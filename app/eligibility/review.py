"""Review lock: which leaves a person has approved, and in exactly which form.

`data/rules/reviews.json` holds, per scheme, the fingerprint of every approved leaf and of
every path's structure. A leaf's fingerprint covers everything the reviewer relied on (the
condition, wording, sources, reading, and the attribute's definition); a path's covers how
its leaves are combined. If either changes later, the leaf is unreviewed again, and the
engine treats it as UNKNOWN.
"""

import hashlib
import json
from dataclasses import asdict
from datetime import date
from pathlib import Path as FilePath
from typing import Any

from pydantic import BaseModel, ConfigDict

from app.eligibility.attributes import REGISTRY
from app.eligibility.schema import Group, Leaf, RuleFile, comparison, leaves


class SchemeReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewed_on: date
    reviewed_by: str = "human"
    paths: dict[str, str]
    leaves: dict[str, str]


def _digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def leaf_fingerprint(leaf: Leaf) -> str:
    test = comparison(leaf)
    attribute = asdict(REGISTRY[test.field]) if test is not None else None
    return _digest([leaf.model_dump(mode="json"), attribute])


def _shape(node: Leaf | Group) -> Any:
    if not isinstance(node, Group):
        return node.id
    kind = "not" if node.not_ is not None else "all" if node.all is not None else "any"
    return {kind: [_shape(c) for c in node.children]}


def path_fingerprints(rules: RuleFile) -> dict[str, str]:
    return {p.id: _digest([rules.coverage, _shape(rules.tree(p))]) for p in rules.paths}


def approve(rules: RuleFile, *, reviewed_on: date, except_ids: frozenset[str]) -> SchemeReview:
    """The review record for a file as it is now, without the rejected leaves."""
    return SchemeReview(
        reviewed_on=reviewed_on,
        paths=path_fingerprints(rules),
        leaves={x.id: leaf_fingerprint(x) for x in rules.all_leaves() if x.id not in except_ids},
    )


def load_reviews(path: FilePath) -> dict[str, SchemeReview]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {scheme: SchemeReview(**review) for scheme, review in raw.items()}


def reviewed_ids(rules: RuleFile, review: SchemeReview | None) -> frozenset[str]:
    """Leaves approved exactly as they are now, in paths whose structure is unchanged.

    A leaf shared by several paths counts only if every one of them is unchanged.
    """
    if review is None:
        return frozenset()
    now = path_fingerprints(rules)
    stale = {
        leaf.id
        for path in rules.paths
        if review.paths.get(path.id) != now[path.id]
        for leaf in leaves(rules.tree(path))
    }
    return frozenset(
        leaf.id
        for leaf in rules.all_leaves()
        if leaf.id not in stale and review.leaves.get(leaf.id) == leaf_fingerprint(leaf)
    )
