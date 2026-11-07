"""The masking pass over everything the eval runner writes or prints (fictional values)."""

import hashlib
import json

import pytest

from eval.redaction import REDACTED, REDACTED_ID, REDACTED_KEY, redact


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "organization `org_01fictional9xyz` hit a limit",
            f"organization `{REDACTED_ID}` hit a limit",
        ),
        ("project proj_02fictional8abc", f"project {REDACTED_ID}"),
        ("project_7fictional3 and acct_7fictional3", f"{REDACTED_ID} and {REDACTED_ID}"),
        ("account_12fictional, user_9fictional", f"{REDACTED_ID}, {REDACTED_ID}"),
        ("key gsk_FictionalKey1234567890abc", f"key {REDACTED_KEY}"),
        ("key gsk_fictional_secret_value_1234", f"key {REDACTED_KEY}"),  # underscores too
        ("sk-fictional-0123456789", REDACTED_KEY),
        ("Bearer abc.DEF-123_xyz~=", f"Bearer {REDACTED}"),
        ("api_key=fictional123 next", f"api_key={REDACTED} next"),
        ("X-API-Key: fictional123", f"X-API-Key: {REDACTED}"),
        ("password : hunter2fictional", f"password : {REDACTED}"),
        ("token AbCdEfGhIjKlMnOpQrStUvWxYz0123456789", f"token {REDACTED_KEY}"),
    ],
)
def test_identifiers_keys_and_credentials_are_masked(text: str, expected: str) -> None:
    assert redact(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        hashlib.sha256(b"x").hexdigest(),  # dataset / file hashes
        "73ca23f4db987b3c",  # chunk ids
        "5617a9f61b028005a4858fdac845db406aefb181",  # model revision
        "20261106T131855Z_dev_retrieval-2",  # run ids
        "https://example.gov.in/doc_urban.pdf#page=7",
        "What are the income limits under PMAY-U 2.0 for EWS (₹3 lakh)?",
        "पीएम किसान की किस्त कब आएगी?",
        "tokens per minute (TPM): Limit 8000, Used 7900",
        "user_message, reset_tokens, output_tokens, org chart, risk-free",
        '{"llm_prompt_version": "answer_v2", "groq_model": "openai/gpt-oss-120b"}',
    ],
)
def test_ordinary_run_content_is_untouched(text: str) -> None:
    assert redact(text) == text


def test_masked_json_stays_valid() -> None:
    data = {"note": 'api_key="fictional123" and Bearer abc', "id": "org_01fictional9xyz"}
    masked = json.loads(redact(json.dumps(data)))
    assert masked == {"note": f'api_key="{REDACTED}" and Bearer {REDACTED}', "id": REDACTED_ID}
