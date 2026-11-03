"""Shared Pydantic models for answers (context.md §11).

`RAGAnswer` / `AnswerSentence` are exactly the structured output the LLM must return.
`RAG_ANSWER_SCHEMA` is the same shape as a strict JSON schema for the provider
(every field required, no extra properties, `abstain_reason` nullable).
"""

from pydantic import BaseModel, ConfigDict, Field


class AnswerSentence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    is_factual: bool
    citations: list[str]


class RAGAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sentences: list[AnswerSentence]
    abstain: bool
    abstain_reason: str | None


RAG_ANSWER_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": ["sentences", "abstain", "abstain_reason"],
    "properties": {
        "sentences": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["text", "is_factual", "citations"],
                "properties": {
                    "text": {"type": "string"},
                    "is_factual": {"type": "boolean"},
                    "citations": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
        "abstain": {"type": "boolean"},
        "abstain_reason": {"type": ["string", "null"]},
    },
}
