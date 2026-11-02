"""Structured logging via structlog, shared with stdlib loggers (uvicorn, httpx, ...).

Every record, including third-party library logs and formatted tracebacks, passes
through `mask_secrets` before it is rendered, so configured secret values never
reach the output.
"""

import logging
import sys
from collections.abc import Iterable
from typing import Any

import structlog

from app.config import Settings

REDACTED = "[REDACTED]"


class SecretMasker:
    """structlog processor that replaces known secret values in any string field."""

    def __init__(self, secrets: Iterable[str]) -> None:
        # Longest first, so a secret that contains another is masked whole.
        self._secrets = sorted({s for s in secrets if s}, key=len, reverse=True)

    def mask(self, text: str) -> str:
        for secret in self._secrets:
            text = text.replace(secret, REDACTED)
        return text

    def _mask_value(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.mask(value)
        if isinstance(value, dict):
            return {k: self._mask_value(v) for k, v in value.items()}
        if isinstance(value, list | tuple):
            return type(value)(self._mask_value(v) for v in value)
        return value

    def __call__(self, logger: Any, method_name: str, event_dict: dict) -> dict:
        if not self._secrets:
            return event_dict
        return {k: self._mask_value(v) for k, v in event_dict.items()}


def _drop_color_message(logger: Any, method_name: str, event_dict: dict) -> dict:
    # uvicorn attaches an ANSI-coloured duplicate of each message as an "extra".
    event_dict.pop("color_message", None)
    return event_dict


def configure_logging(settings: Settings) -> None:
    masker = SecretMasker(settings.secret_values())
    shared: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.ExtraAdder(),
        _drop_color_message,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.format_exc_info,  # traceback -> string, so it gets masked
        masker,
    ]
    renderer: Any = (
        structlog.processors.JSONRenderer(ensure_ascii=False)
        if settings.log_format == "json"
        else structlog.dev.ConsoleRenderer(colors=False)
    )

    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.PositionalArgumentsFormatter(),
            *shared,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared,
        processors=[structlog.stdlib.ProcessorFormatter.remove_processors_meta, renderer],
    )
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(settings.log_level)
    # Let uvicorn's loggers propagate to the root handler instead of their own.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logging.getLogger(name).handlers = []
        logging.getLogger(name).propagate = True


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    return structlog.stdlib.get_logger(name)
