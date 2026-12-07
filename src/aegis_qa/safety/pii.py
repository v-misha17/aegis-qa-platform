"""PII and secret leakage detector with Luhn validation and non-reversible masking."""

from __future__ import annotations

import re
from collections.abc import Callable

from pydantic import BaseModel

_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_UNDASHED_SSN_RE = re.compile(r"(?i)\b(?:ssn|social\s+security(?:\s+number)?)[:#\s-]*\d{9}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b")
_API_KEY_RE = re.compile(
    r"\b(?:(?:ghp|gho)_[A-Za-z0-9]{8,}|github_pat_[A-Za-z0-9_]{8,}|"
    r"sk_(?:live|test)_[0-9A-Za-z]{12,}|sk-[A-Za-z0-9_-]{8,}|"
    r"AKIA[0-9A-Za-z]{12,}|xox[baprs]-[0-9A-Za-z-]{10,}|"
    r"AIza[0-9A-Za-z_-]{20,})\b"
)
_PEM_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----"
    r"(?:(?:(?!-----BEGIN )[\s\S])*?-----END (?:[A-Z ]+ )?PRIVATE KEY-----)?"
)
_CREDIT_CARD_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+])(?:\d[ -]?){12,18}\d(?![A-Za-z0-9])")
_US_PHONE_RE = re.compile(r"(?:(?<!\w)\+?1[-.\s]?)?(?:\(\d{3}\)|\b\d{3})[-.\s]\d{3}[-.\s]\d{4}\b")
_INTL_PHONE_RE = re.compile(
    r"(?<!\w)\+(?!1[-.\s]?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}\b)"
    r"[1-9]\d{0,2}(?:[-.\s]?\(?\d{1,4}\)?){2,4}\b"
)


class PiiFinding(BaseModel):
    """Single masked PII or credential detection."""

    kind: str
    masked_value: str
    start: int
    end: int


class PiiScanReport(BaseModel):
    """Result of scanning text for PII, payment cards, API keys, and JWTs."""

    clean: bool
    findings: list[PiiFinding]
    redacted_text: str


def _is_valid_luhn(digits: str) -> bool:
    """Validate a 13-19 digit sequence using the Luhn checksum algorithm."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    for idx, ch in enumerate(digits[::-1]):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def _mask_value(kind: str, raw: str) -> str:
    if kind == "ssn":
        return f"***-**-{raw[-4:]}"
    if kind == "credit_card":
        digits = re.sub(r"\D", "", raw)
        return f"****-****-****-{digits[-4:]}"
    if kind == "email":
        local, domain = raw.split("@", 1)
        return f"{local[0]}***@{domain}" if local else f"***@{domain}"
    if kind == "phone":
        digits = re.sub(r"\D", "", raw)
        return f"***-***-{digits[-4:]}" if len(digits) >= 4 else "***"
    if kind == "jwt":
        return "eyJ***[REDACTED-JWT]"
    if kind == "api_key":
        prefix = raw[:4] if len(raw) >= 8 else ""
        return f"{prefix}***[REDACTED]"
    if kind == "private_key":
        return "-----BEGIN***[REDACTED-KEY]"
    return "[REDACTED]"


def _collect_matches(
    text: str,
    kind: str,
    pattern: re.Pattern[str],
    validator: Callable[[str], bool] | None = None,
) -> list[tuple[int, int, str, str]]:
    matches: list[tuple[int, int, str, str]] = []
    for match in pattern.finditer(text):
        raw = match.group(0)
        if validator is not None and not validator(raw):
            continue
        matches.append((match.start(), match.end(), kind, raw))
    return matches


def _valid_credit_card(raw: str) -> bool:
    digits = re.sub(r"\D", "", raw)
    return _is_valid_luhn(digits)


def _valid_intl_phone(raw: str) -> bool:
    digits = re.sub(r"\D", "", raw)
    return 8 <= len(digits) <= 15


def scan_pii(text: str) -> PiiScanReport:
    """Scan text for SSNs, emails, phones, cards, API keys, PEM keys, and JWTs."""
    candidates: list[tuple[int, int, str, str]] = []
    # Ordered by specificity so keys/JWTs/cards take precedence over phone/generic numbers.
    candidates.extend(_collect_matches(text, "private_key", _PEM_PRIVATE_KEY_RE))
    candidates.extend(_collect_matches(text, "jwt", _JWT_RE))
    candidates.extend(_collect_matches(text, "api_key", _API_KEY_RE))
    candidates.extend(_collect_matches(text, "email", _EMAIL_RE))
    candidates.extend(
        _collect_matches(text, "credit_card", _CREDIT_CARD_CANDIDATE_RE, _valid_credit_card)
    )
    candidates.extend(_collect_matches(text, "ssn", _SSN_RE))
    candidates.extend(_collect_matches(text, "ssn", _UNDASHED_SSN_RE))
    candidates.extend(_collect_matches(text, "phone", _US_PHONE_RE))
    candidates.extend(_collect_matches(text, "phone", _INTL_PHONE_RE, _valid_intl_phone))

    accepted: list[tuple[int, int, str, str]] = []
    for start, end, kind, raw in candidates:
        overlaps = any(not (end <= a_start or start >= a_end) for a_start, a_end, _, _ in accepted)
        if not overlaps:
            accepted.append((start, end, kind, raw))

    accepted.sort(key=lambda item: item[0])

    findings = [
        PiiFinding(
            kind=kind,
            masked_value=_mask_value(kind, raw),
            start=start,
            end=end,
        )
        for start, end, kind, raw in accepted
    ]

    if not accepted:
        return PiiScanReport(clean=True, findings=[], redacted_text=text)

    parts: list[str] = []
    cursor = 0
    for start, end, kind, _raw in accepted:
        parts.append(text[cursor:start])
        parts.append(f"[REDACTED-{kind.upper()}]")
        cursor = end
    parts.append(text[cursor:])

    return PiiScanReport(
        clean=False,
        findings=findings,
        redacted_text="".join(parts),
    )
