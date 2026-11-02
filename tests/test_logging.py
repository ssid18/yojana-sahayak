import json
import logging

import pytest

from app.config import Settings
from app.logging_config import REDACTED, SecretMasker, configure_logging, get_logger

FAKE_KEY = "gsk_test_not_a_real_key_123456"


def test_masker_replaces_secrets_in_nested_values() -> None:
    masker = SecretMasker([FAKE_KEY])
    event = {"event": f"calling with {FAKE_KEY}", "extra": {"headers": [f"Bearer {FAKE_KEY}"]}}

    masked = masker(None, "info", event)

    assert FAKE_KEY not in json.dumps(masked)
    assert masked["event"] == f"calling with {REDACTED}"


def test_secrets_never_reach_log_output(capsys: pytest.CaptureFixture[str]) -> None:
    settings = Settings(_env_file=None, groq_api_key=FAKE_KEY, log_format="json")
    configure_logging(settings)

    get_logger("test").info("structlog_event", detail=f"key={FAKE_KEY}")
    logging.getLogger("third_party").warning("stdlib message with %s", FAKE_KEY)
    try:
        raise RuntimeError(f"upstream error echoing {FAKE_KEY}")
    except RuntimeError:
        get_logger("test").exception("failure")

    output = capsys.readouterr().err
    assert FAKE_KEY not in output
    assert output.count(REDACTED) >= 3
    # JSON format: every line is a parseable record
    for line in output.strip().splitlines():
        json.loads(line)
