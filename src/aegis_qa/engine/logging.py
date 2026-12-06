"""Structured JSON logging with recursive secret and PII redaction."""

from __future__ import annotations

import logging
import re
import sys
from typing import Any

import structlog

_REDACTED = "[REDACTED]"

_SCRUB_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Key-value pairs for github_token and *_API_KEY
    (
        re.compile(
            r"""(\b(?:github_token|[A-Za-z0-9_]*_API_KEY)\b\s*[:=]\s*["']?)([^\s"',;}\]]+)(["']?)""",
            re.IGNORECASE,
        ),
        rf"\1{_REDACTED}\3",
    ),
    # HTTP Bearer authorization tokens
    (
        re.compile(r"(\bBearer\s+)([A-Za-z0-9._~+/=-]+)", re.IGNORECASE),
        rf"\1{_REDACTED}",
    ),
    # GitHub personal access / OAuth tokens
    (
        re.compile(r"\b(?:ghp|gho|github_pat)_[A-Za-z0-9_]{4,}\b"),
        _REDACTED,
    ),
    # OpenAI / Anthropic style sk- keys
    (
        re.compile(r"\bsk-[A-Za-z0-9_-]{4,}\b"),
        _REDACTED,
    ),
    # AWS Access Key IDs
    (
        re.compile(r"\bAKIA[0-9A-Za-z]{4,}\b"),
        _REDACTED,
    ),
    # US Social Security Numbers
    (
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        _REDACTED,
    ),
)

_SENSITIVE_KEY_PATTERN = re.compile(
    r"^(?:github_token|.*_api_key|api_key|.*_secret|secret_.*|secret|access_token|authorization|password)$",
    re.IGNORECASE,
)


class _DynamicStdout:
    """Proxy delegating writes to the active sys.stdout (compatible with pytest capsys)."""

    def write(self, message: str) -> int:
        return sys.stdout.write(message)

    def flush(self) -> None:
        sys.stdout.flush()


def scrub_sensitive_text(value: str) -> str:
    """Redact credentials, API keys, bearer tokens, and SSNs from a string."""
    scrubbed = value
    for pattern, replacement in _SCRUB_PATTERNS:
        scrubbed = pattern.sub(replacement, scrubbed)
    return scrubbed


def _scrub_value(value: Any, key: str | None = None) -> Any:
    """Recursively scrub strings, dicts, lists, and tuples."""
    if isinstance(value, str):
        if key and _SENSITIVE_KEY_PATTERN.search(key):
            return _REDACTED
        return scrub_sensitive_text(value)
    if isinstance(value, dict):
        return {k: _scrub_value(v, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_scrub_value(item) for item in value)
    return value


def _scrub_event_processor(
    _logger: Any, _method_name: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """Structlog processor that redacts sensitive values across the entire event dict."""
    return {k: _scrub_value(v, str(k)) for k, v in event_dict.items()}


def configure_logging(
    json_output: bool = True, log_level: str = "INFO"
) -> structlog.stdlib.BoundLogger:
    """Configure structlog with secret/PII scrubbing and return a bound logger."""
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    renderer: Any = (
        structlog.processors.JSONRenderer()
        if json_output
        else structlog.dev.ConsoleRenderer(colors=False)
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            _scrub_event_processor,
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(numeric_level),
        context_class=dict,
        logger_factory=structlog.WriteLoggerFactory(file=_DynamicStdout()),
        cache_logger_on_first_use=False,
    )
    return structlog.get_logger("aegis_qa")
