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


LONG_URL = (
    "https://pmay-urban.gov.in/uploads/guidelines/"
    "PMAYU2OperationalGuidelinesFinalVersion2024Rev3.pdf#page=17"
)


def realistic_row() -> dict:
    """A full-mode result line as the runner writes it (fictional content)."""
    return {
        "id": "d031",
        "question": "What are the annual income limits for EWS, LIG and MIG under PMAY-U 2.0?",
        "context": ["73ca23f4db987b3c", "0eddcf43440ab073", "e4b1adfc4bc7a7cb"],
        "answer": {
            "sentences": [
                {
                    "text": "PMAY-U: The annual income limit for EWS is up to ₹3 lakh, for LIG "
                    "up to ₹6 lakh, and for MIG up to ₹9 lakh.",
                    "is_factual": True,
                    "chunk_ids": ["73ca23f4db987b3c"],
                    "citation_numbers": [1],
                },
                {"text": "पात्रता के लिए आधिकारिक पोर्टल देखें।", "is_factual": False},
            ],
            "citations": [
                {
                    "number": 1,
                    "chunk_id": "73ca23f4db987b3c",
                    "doc_id": "pmay_u_operational_guidelines",
                    "section": "Interest Subsidy Scheme (ISS)",
                    "link": LONG_URL,
                },
                {
                    "number": 2,
                    "chunk_id": "65a4786d7fd8bc89",
                    "doc_id": "pm_kisan_operational_guidelines",
                    "link": "https://pmkisan.gov.in/Documents/"
                    "RevisedPM-KISANOperationalGuidelines(English).pdf#page=3",
                },
            ],
        },
        "fingerprint_sha256": hashlib.sha256(b"run").hexdigest(),
    }


def test_realistic_records_pass_through_unchanged_with_zero_counts() -> None:
    from eval.redaction import RULE_NAMES, redact_counts

    for text in (json.dumps(realistic_row(), ensure_ascii=False), json.dumps(realistic_row())):
        masked, counts = redact_counts(text)
        assert masked == text
        assert counts == dict.fromkeys(RULE_NAMES, 0)


def test_long_mixed_case_url_segments_survive_but_ids_in_urls_do_not() -> None:
    from eval.redaction import redact_counts

    # The same token outside a URL still looks like a key and is masked.
    assert redact("PMAYU2OperationalGuidelinesFinalVersion2024Rev3") == REDACTED_KEY
    assert redact(LONG_URL) == LONG_URL
    masked, counts = redact_counts("see https://example.gov.in/a?org=org_01fictional9xyz end")
    assert masked == f"see https://example.gov.in/a?org={REDACTED_ID} end"
    assert counts["account_id"] == 1 and counts["long_token"] == 0


def test_counts_are_per_rule_and_never_carry_values() -> None:
    from eval.redaction import redact_counts

    text = "org_01fictional9xyz proj_02fictional8abc gsk_FictionalKey1234567890 Bearer abc123"
    _, counts = redact_counts(text)
    assert counts == {
        "bearer_token": 1,
        "credential": 0,
        "groq_key": 1,
        "sk_key": 0,
        "account_id": 2,
        "long_token": 0,
    }
    assert all(isinstance(n, int) for n in counts.values())
