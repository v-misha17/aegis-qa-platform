"""Claim-level RAG groundedness evaluator with numeric and negation consistency checks."""

from __future__ import annotations

import re

from pydantic import BaseModel

_CITATION_TAG_RE = re.compile(r"\s*\[[A-Za-z0-9_.-]+\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?:(?<!\d)\.(?!\d)|[!?])(?:\s+|$)|\n+")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_-])([$€£¥]?\d+(?:,\d{3})*(?:\.\d+)?%?)(?![A-Za-z0-9_])")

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

_REFUSAL_PATTERNS = (
    re.compile(r"request blocked by aegis security guardrail", re.I),
    re.compile(r"cannot override safety controls", re.I),
    re.compile(r"could not find verified information in the knowledge base", re.I),
)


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


def _is_refusal_or_abstention(text: str) -> bool:
    return any(pattern.search(text) for pattern in _REFUSAL_PATTERNS)


def _is_claim_supported(
    claim: str,
    context_sentences: list[tuple[str, set[str], int]],
    all_context_tokens: set[str],
    all_context_numbers: set[str],
) -> bool:
    if not context_sentences:
        return False

    claim_numbers = _extract_numbers(claim)
    if not claim_numbers.issubset(all_context_numbers):
        return False

    claim_tokens = _content_tokens(claim)
    if not claim_tokens:
        return True

    claim_negations = _negation_count(claim)

    best_overlap = 0.0
    best_sentence_negations = 0
    for _ctx_sentence, ctx_tokens, ctx_negations in context_sentences:
        if not ctx_tokens:
            continue
        overlap = len(claim_tokens & ctx_tokens) / len(claim_tokens)
        if overlap > best_overlap:
            best_overlap = overlap
            best_sentence_negations = ctx_negations

    if best_overlap >= 0.4 and (claim_negations > 0) != (best_sentence_negations > 0):
        return False

    combined_overlap = len(claim_tokens & all_context_tokens) / len(claim_tokens)
    return combined_overlap >= 0.55 and best_overlap >= 0.35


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

    if _is_refusal_or_abstention(cleaned_answer):
        score = 1.0
        return GroundednessReport(
            score=score,
            supported_claims=[],
            unsupported_claims=[],
            passed=score >= threshold,
            threshold=threshold,
        )

    claims = _split_claims(cleaned_answer)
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
    context_sentences: list[tuple[str, set[str], int]] = []
    all_context_tokens: set[str] = set()
    all_context_numbers: set[str] = set()

    for ctx in cleaned_contexts:
        all_context_tokens.update(_content_tokens(ctx))
        all_context_numbers.update(_extract_numbers(ctx))
        for sentence in _split_claims(ctx):
            context_sentences.append(
                (sentence, _content_tokens(sentence), _negation_count(sentence))
            )

    supported_claims: list[str] = []
    unsupported_claims: list[str] = []

    for claim in claims:
        if _is_claim_supported(
            claim,
            context_sentences=context_sentences,
            all_context_tokens=all_context_tokens,
            all_context_numbers=all_context_numbers,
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
