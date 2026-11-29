"""Deterministic eligibility engine: rule files + a person's answers -> a verdict.

General rule: where the sources are silent, ambiguous or conflict, the result is unknown,
never not-eligible. Rule files express such points as blocked leaves (`schema.Blocked`),
which can never decide a verdict. No LLM is involved, and answers are never stored or
logged.
"""
