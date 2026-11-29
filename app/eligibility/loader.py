"""Load rule files, check them against the document manifest, and apply the review lock."""

import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from app.config import PROJECT_ROOT
from app.eligibility.review import load_reviews, reviewed_ids
from app.eligibility.schema import RuleFile
from ingestion.manifest import load_manifest
from ingestion.sources import load_sources

DATA_DIR = PROJECT_ROOT / "data"
REVIEWS_FILE = "reviews.json"


class RulesError(ValueError):
    """A rule file is invalid or does not match the indexed documents."""


@dataclass(frozen=True)
class RuleBook:
    rules: RuleFile
    reviewed: frozenset[str]
    notices: tuple[str, ...]  # staleness notices of the documents the rules come from


def parse_rules(path: Path) -> RuleFile:
    try:
        rules = RuleFile.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (ValidationError, json.JSONDecodeError) as exc:
        raise RulesError(f"{path.name}: {exc}") from None
    if rules.scheme_id != path.stem:
        raise RulesError(f"{path.name}: scheme_id is {rules.scheme_id}")
    return rules


def check_documents(rules: RuleFile, data_dir: Path) -> None:
    """Every document must be the latest indexed version, of the same scheme, with the same
    content. Otherwise the clauses and pages may no longer be right."""
    rows = load_manifest(data_dir / "manifest.csv")
    for document in rules.documents:
        versions = [r for r in rows if r.doc_id == document.doc_id]
        if not versions:
            raise RulesError(f"{rules.scheme_id}: {document.doc_id} is not indexed")
        latest = max(versions, key=lambda r: r.version)
        if latest.scheme_id != rules.scheme_id:
            raise RulesError(f"{rules.scheme_id}: {document.doc_id} is {latest.scheme_id}")
        if (latest.version, latest.content_hash) != (document.version, document.content_hash):
            raise RulesError(
                f"{rules.scheme_id}: {document.doc_id} has changed (indexed version "
                f"{latest.version}); check the rules against it"
            )


def load_rules(scheme_id: str, data_dir: Path = DATA_DIR) -> RuleBook:
    path = data_dir / "rules" / f"{scheme_id}.json"
    if not path.is_file():
        raise RulesError(f"no rules for {scheme_id}")
    rules = parse_rules(path)
    check_documents(rules, data_dir)
    doc_ids = {d.doc_id for d in rules.documents}
    notices = [
        s.staleness_notice
        for s in load_sources(data_dir / "sources.csv")
        if s.doc_id in doc_ids and s.staleness_notice
    ]
    reviews = load_reviews(data_dir / "rules" / REVIEWS_FILE)
    return RuleBook(rules, reviewed_ids(rules, reviews.get(scheme_id)), tuple(notices))
