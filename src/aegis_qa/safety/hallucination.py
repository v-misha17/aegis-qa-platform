"""Unsupported number and proper-noun hallucination detector for RAG answers."""

from __future__ import annotations

import re

from pydantic import BaseModel

from aegis_qa.safety.groundedness import extract_non_refusal_claims

_CITATION_TAG_RE = re.compile(r"\s*\[[A-Za-z0-9_.-]+\]")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_-])([$€£¥]?\d+(?:,\d{3})*(?:\.\d+)?%?)(?![A-Za-z0-9_])")
_ENTITY_RE = re.compile(r"\b[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*\b")
_SENTENCE_START_CHECK_RE = re.compile(r"(?:^|(?<!\d)[.!?]\s+|\n\s*|[:;]\s*|[-*•]\s+)$")

_SENTENCE_STARTER_STOPWORDS = frozenset(
    {
        "a",
        "accordingly",
        "additionally",
        "after",
        "all",
        "also",
        "although",
        "always",
        "an",
        "and",
        "any",
        "as",
        "at",
        "because",
        "before",
        "between",
        "both",
        "but",
        "by",
        "consequently",
        "during",
        "each",
        "even",
        "every",
        "few",
        "finally",
        "first",
        "for",
        "from",
        "furthermore",
        "generally",
        "he",
        "hence",
        "here",
        "however",
        "i",
        "if",
        "importantly",
        "in",
        "indeed",
        "instead",
        "it",
        "its",
        "just",
        "lastly",
        "many",
        "meanwhile",
        "moreover",
        "most",
        "never",
        "nevertheless",
        "next",
        "no",
        "none",
        "nonetheless",
        "not",
        "notably",
        "note",
        "of",
        "on",
        "only",
        "or",
        "otherwise",
        "our",
        "overall",
        "please",
        "second",
        "she",
        "since",
        "so",
        "some",
        "specifically",
        "still",
        "such",
        "summary",
        "that",
        "the",
        "their",
        "then",
        "there",
        "therefore",
        "these",
        "they",
        "third",
        "this",
        "those",
        "through",
        "thus",
        "to",
        "under",
        "usually",
        "we",
        "when",
        "where",
        "while",
        "with",
        "without",
        "yes",
        "yet",
        "you",
        "your",
    }
)


class HallucinationReport(BaseModel):
    """Structured hallucination detection result."""

    unsupported_numbers: list[str]
    unsupported_entities: list[str]
    hallucination_rate: float
    passed: bool


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def _is_sentence_start(text: str, start_idx: int) -> bool:
    prefix = text[:start_idx]
    return bool(_SENTENCE_START_CHECK_RE.search(prefix))


def _extract_entities(text: str) -> list[str]:
    entities: list[str] = []
    for match in _ENTITY_RE.finditer(text):
        token = match.group(0)
        if len(token) == 1 and token in {"I", "A"}:
            continue
        if _is_sentence_start(text, match.start()) and token.lower() in _SENTENCE_STARTER_STOPWORDS:
            continue
        entities.append(token)
    return _dedupe_preserve_order(entities)


def _extract_numbers(text: str) -> list[str]:
    return _dedupe_preserve_order(_NUMBER_RE.findall(text))


def _entity_in_contexts(entity: str, contexts_text: str) -> bool:
    if not contexts_text:
        return False
    pattern = re.compile(
        rf"(?<![A-Za-z0-9_-]){re.escape(entity)}(?![A-Za-z0-9_-])",
        re.IGNORECASE,
    )
    return bool(pattern.search(contexts_text))


def detect_hallucinations(
    answer: str,
    contexts: list[str],
    max_hallucination_rate: float = 0.0,
) -> HallucinationReport:
    """Detect numbers and capitalized entities in an answer that lack context support."""
    cleaned_answer = _CITATION_TAG_RE.sub("", answer).strip()
    if not cleaned_answer:
        return HallucinationReport(
            unsupported_numbers=[],
            unsupported_entities=[],
            hallucination_rate=0.0,
            passed=0.0 <= max_hallucination_rate,
        )

    is_pure_refusal, non_refusal_claims = extract_non_refusal_claims(cleaned_answer)
    if is_pure_refusal:
        return HallucinationReport(
            unsupported_numbers=[],
            unsupported_entities=[],
            hallucination_rate=0.0,
            passed=0.0 <= max_hallucination_rate,
        )

    eval_text = "\n".join(non_refusal_claims) if non_refusal_claims else cleaned_answer

    contexts_text = "\n".join(_CITATION_TAG_RE.sub("", ctx) for ctx in contexts if ctx)
    context_numbers = {num.replace(",", "") for num in _extract_numbers(contexts_text)}

    answer_numbers = _extract_numbers(eval_text)
    answer_entities = _extract_entities(eval_text)

    unsupported_numbers = [
        num for num in answer_numbers if num.replace(",", "") not in context_numbers
    ]
    unsupported_entities = [
        ent for ent in answer_entities if not _entity_in_contexts(ent, contexts_text)
    ]

    total_items = len(answer_numbers) + len(answer_entities)
    unsupported_count = len(unsupported_numbers) + len(unsupported_entities)
    hallucination_rate = round(unsupported_count / total_items, 4) if total_items > 0 else 0.0

    return HallucinationReport(
        unsupported_numbers=unsupported_numbers,
        unsupported_entities=unsupported_entities,
        hallucination_rate=hallucination_rate,
        passed=hallucination_rate <= max_hallucination_rate,
    )
