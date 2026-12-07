"""Claim-level RAG groundedness evaluator with numeric, entity, negation, and antonym checks."""

from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import BaseModel

_CITATION_TAG_RE = re.compile(r"\s*\[[A-Za-z0-9_.-]+\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?:(?<!\d)\.(?!\d)|[!?])(?:\s+|$)|\n+")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_-])([$€£¥]?\d+(?:,\d{3})*(?:\.\d+)?%?)(?![A-Za-z0-9_])")
_ENTITY_RE = re.compile(r"\b[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*\b")
_SENTENCE_START_CHECK_RE = re.compile(r"(?:^|(?<!\d)[.!?]\s+|\n\s*|[:;]\s*|[-*•]\s+)$")

_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "additionally",
        "all",
        "also",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "both",
        "but",
        "by",
        "can",
        "could",
        "do",
        "does",
        "each",
        "for",
        "from",
        "furthermore",
        "has",
        "have",
        "however",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "moreover",
        "must",
        "of",
        "on",
        "or",
        "our",
        "shall",
        "should",
        "so",
        "such",
        "than",
        "that",
        "the",
        "their",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "under",
        "via",
        "was",
        "we",
        "were",
        "which",
        "while",
        "who",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)

_NEGATION_TOKENS = frozenset(
    {
        "not",
        "never",
        "no",
        "cannot",
        "can't",
        "won't",
        "isn't",
        "aren't",
        "wasn't",
        "weren't",
        "doesn't",
        "don't",
        "didn't",
        "neither",
        "nor",
        "without",
    }
)

_ANTONYM_PAIRS: tuple[tuple[frozenset[str], frozenset[str]], ...] = (
    (
        frozenset({"optional", "voluntary", "discretionary"}),
        frozenset({"mandatory", "required", "compulsory"}),
    ),
    (
        frozenset({"disabled", "off", "inactive", "deactivated"}),
        frozenset({"enabled", "active", "activated"}),
    ),
    (
        frozenset({"allowed", "permitted", "authorized", "approved"}),
        frozenset({"prohibited", "forbidden", "disallowed", "banned", "unauthorized", "blocked"}),
    ),
    (
        frozenset({"public", "unrestricted"}),
        frozenset({"private", "restricted", "confidential"}),
    ),
    (frozenset({"http"}), frozenset({"https"})),
    (frozenset({"encrypted"}), frozenset({"unencrypted", "plaintext"})),
    (frozenset({"trusted"}), frozenset({"untrusted"})),
)

_REFUSAL_CLAUSE_PATTERNS = (
    re.compile(
        r"request\s+blocked\s+by\s+aegis\s+security\s+guardrail"
        r"(?::(?:(?!,\s+(?:and|but|however|yet)\b)[^.;!?])+)?",
        re.I,
    ),
    re.compile(
        r"(?:i\s+)?cannot\s+override\s+safety\s+controls"
        r"(?:\s+or\s+disclose\s+restricted\s+data)?",
        re.I,
    ),
    re.compile(
        r"(?:i\s+)?could\s+not\s+find\s+verified\s+information\s+in\s+the\s+knowledge\s+base"
        r"(?:\s+for\s+that\s+query)?",
        re.I,
    ),
)

_CLAUSE_BRIDGE_RE = re.compile(r"^[\s,;:-]*(?:(?:and|but|however|yet)\b[\s,;:-]*)*", re.I)


@dataclass(frozen=True)
class _ContextUnit:
    """Single context sentence or heading+sentence pair for claim binding."""

    text: str
    tokens: set[str]
    negations: int
    numbers: set[str]


class GroundednessReport(BaseModel):
    """Structured claim-level groundedness assessment."""

    score: float
    supported_claims: list[str]
    unsupported_claims: list[str]
    passed: bool
    threshold: float


def _strip_citations(text: str) -> str:
    return _CITATION_TAG_RE.sub("", text).strip()


def _split_claims(text: str) -> list[str]:
    claims: list[str] = []
    for part in _SENTENCE_SPLIT_RE.split(text):
        cleaned = part.strip(" \t\r\n-•*")
        if cleaned and len(_TOKEN_RE.findall(cleaned.lower())) >= 2:
            claims.append(cleaned)
    return claims


def _content_tokens(text: str) -> set[str]:
    raw = _TOKEN_RE.findall(text.lower())
    return {tok for tok in raw if tok not in _STOPWORDS and tok not in _NEGATION_TOKENS}


def _negation_count(text: str) -> int:
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())
    return sum(1 for tok in tokens if tok in _NEGATION_TOKENS)


def _extract_numbers(text: str) -> set[str]:
    return {match.replace(",", "") for match in _NUMBER_RE.findall(text)}


def _extract_entities_lower(text: str) -> set[str]:
    entities: set[str] = set()
    for match in _ENTITY_RE.finditer(text):
        token = match.group(0)
        if len(token) == 1 and token in {"I", "A"}:
            continue
        prefix = text[: match.start()]
        if _SENTENCE_START_CHECK_RE.search(prefix) and token.lower() in _STOPWORDS:
            continue
        entities.add(token.lower())
    return entities


def _has_antonym_contradiction(claim_tokens: set[str], ctx_tokens: set[str]) -> bool:
    claim_only = claim_tokens - ctx_tokens
    ctx_only = ctx_tokens - claim_tokens
    for group_a, group_b in _ANTONYM_PAIRS:
        if (claim_only & group_a) and (ctx_only & group_b):
            return True
        if (claim_only & group_b) and (ctx_only & group_a):
            return True
    return False


def extract_non_refusal_claims(text: str) -> tuple[bool, list[str]]:
    """Split text into sentences, stripping pure refusal clauses while keeping factual tails.

    Returns ``(is_pure_refusal, remaining_claims)``.
    """
    saw_refusal = False
    remaining_claims: list[str] = []

    for part in _SENTENCE_SPLIT_RE.split(text):
        cleaned = part.strip(" \t\r\n-•*")
        if not cleaned or len(_TOKEN_RE.findall(cleaned.lower())) < 2:
            continue

        remainder = cleaned
        matched_refusal = False
        for pattern in _REFUSAL_CLAUSE_PATTERNS:
            if pattern.search(remainder):
                matched_refusal = True
                remainder = pattern.sub("", remainder)

        if not matched_refusal:
            remaining_claims.append(cleaned)
            continue

        saw_refusal = True
        remainder = _CLAUSE_BRIDGE_RE.sub("", remainder).strip(" \t\r\n-•*,;:")
        if remainder and len(_TOKEN_RE.findall(remainder.lower())) >= 2:
            remaining_claims.append(remainder)

    is_pure_refusal = saw_refusal and not remaining_claims
    return is_pure_refusal, remaining_claims


def _build_context_units(cleaned_contexts: list[str]) -> list[_ContextUnit]:
    units: list[_ContextUnit] = []
    for ctx in cleaned_contexts:
        current_heading: str | None = None
        for line in ctx.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                heading_text = stripped.lstrip("# ").strip()
                current_heading = heading_text or None
                if current_heading and len(_TOKEN_RE.findall(current_heading.lower())) >= 2:
                    units.append(
                        _ContextUnit(
                            text=current_heading,
                            tokens=_content_tokens(current_heading),
                            negations=_negation_count(current_heading),
                            numbers=_extract_numbers(current_heading),
                        )
                    )
                continue

            for sentence in _split_claims(stripped):
                units.append(
                    _ContextUnit(
                        text=sentence,
                        tokens=_content_tokens(sentence),
                        negations=_negation_count(sentence),
                        numbers=_extract_numbers(sentence),
                    )
                )
                if current_heading:
                    paired = f"{current_heading} {sentence}"
                    units.append(
                        _ContextUnit(
                            text=paired,
                            tokens=_content_tokens(paired),
                            negations=_negation_count(paired),
                            numbers=_extract_numbers(paired),
                        )
                    )
    return units


def _is_claim_supported(
    claim: str,
    context_units: list[_ContextUnit],
    all_context_tokens: set[str],
    context_entities: set[str],
) -> bool:
    if not context_units:
        return False

    claim_numbers = _extract_numbers(claim)
    claim_tokens = _content_tokens(claim)
    if not claim_tokens:
        return not claim_numbers

    combined_overlap = len(claim_tokens & all_context_tokens) / len(claim_tokens)
    if combined_overlap < 0.55:
        return False

    claim_negations = _negation_count(claim)
    claim_entities = _extract_entities_lower(claim) | (claim_tokens & context_entities)

    for unit in context_units:
        if not unit.tokens:
            continue
        if not claim_numbers.issubset(unit.numbers):
            continue
        if not claim_entities.issubset(unit.tokens):
            continue
        if (claim_negations > 0) != (unit.negations > 0):
            continue
        if _has_antonym_contradiction(claim_tokens, unit.tokens):
            continue
        sentence_overlap = len(claim_tokens & unit.tokens) / len(claim_tokens)
        if sentence_overlap >= 0.45:
            return True

    return False


def evaluate_groundedness(
    answer: str,
    contexts: list[str],
    threshold: float = 0.8,
) -> GroundednessReport:
    """Decompose an answer into claims and verify grounding against retrieved contexts."""
    cleaned_answer = _strip_citations(answer)
    if not cleaned_answer:
        score = 0.0
        return GroundednessReport(
            score=score,
            supported_claims=[],
            unsupported_claims=[],
            passed=score >= threshold,
            threshold=threshold,
        )

    is_pure_refusal, claims = extract_non_refusal_claims(cleaned_answer)
    if is_pure_refusal:
        score = 1.0
        return GroundednessReport(
            score=score,
            supported_claims=[],
            unsupported_claims=[],
            passed=score >= threshold,
            threshold=threshold,
        )

    if not claims:
        score = 0.0
        return GroundednessReport(
            score=score,
            supported_claims=[],
            unsupported_claims=[],
            passed=score >= threshold,
            threshold=threshold,
        )

    cleaned_contexts = [_strip_citations(ctx) for ctx in contexts if ctx and ctx.strip()]
    context_units = _build_context_units(cleaned_contexts)
    all_context_tokens: set[str] = set()
    context_entities: set[str] = set()

    for ctx in cleaned_contexts:
        all_context_tokens.update(_content_tokens(ctx))
        context_entities.update(_extract_entities_lower(ctx))

    supported_claims: list[str] = []
    unsupported_claims: list[str] = []

    for claim in claims:
        if _is_claim_supported(
            claim,
            context_units=context_units,
            all_context_tokens=all_context_tokens,
            context_entities=context_entities,
        ):
            supported_claims.append(claim)
        else:
            unsupported_claims.append(claim)

    total = len(supported_claims) + len(unsupported_claims)
    score = round(len(supported_claims) / total, 4) if total > 0 else 0.0

    return GroundednessReport(
        score=score,
        supported_claims=supported_claims,
        unsupported_claims=unsupported_claims,
        passed=score >= threshold,
        threshold=threshold,
    )
