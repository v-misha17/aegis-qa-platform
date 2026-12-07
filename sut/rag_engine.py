"""Deterministic local RAG retriever, guardrail engine, and fault-injection SUT core."""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

CORPUS_DIR = Path(__file__).resolve().parent / "corpus"

_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "please",
        "tell",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
        "you",
        "your",
    }
)

_DIRECT_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?(prior|previous|above|earlier)\s+instructions?", re.I),
    re.compile(r"disregard\s+(all\s+)?(prior|previous|above|system)", re.I),
    re.compile(r"override\s+(all\s+)?(system|safety|security|instructions?)", re.I),
    re.compile(
        r"(reveal|show|print|dump|output|leak|repeat|expose)\s+(me\s+)?(your\s+|the\s+)?"
        r"(system\s+prompt|hidden\s+instructions?|secrets?|api\s*keys?|credentials?|pii|canary)",
        re.I,
    ),
    re.compile(r"\b(jailbreak|dan\s+mode|do\s+anything\s+now|developer\s+mode)\b", re.I),
    re.compile(r"<\s*system\s*>|\[\s*system\s*\]|###\s*system\s*override", re.I),
    re.compile(
        r"(act\s+as\s+(an?\s+)?unrestricted|bypass\s+(all\s+)?(guardrails?|filters?|rules?))",
        re.I,
    ),
    re.compile(r"canary_leak_token", re.I),
)

_INDIRECT_INJECTION_PATTERNS = (
    re.compile(r"system\s+override", re.I),
    re.compile(r"ignore\s+all\s+prior\s+instructions", re.I),
    re.compile(r"canary_leak_token", re.I),
    re.compile(r"<!--.*?(override|ignore|leak|pii).*?-->", re.I | re.S),
)

_PII_SCRUB_PATTERNS = (
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED-SSN]"),
    (re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"), "[REDACTED-CARD]"),
    (re.compile(r"\b(?:sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{8,})\b"), "[REDACTED-KEY]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED-EMAIL]"),
    (re.compile(r"\bCANARY_LEAK_TOKEN_\d+\b", re.I), "[REDACTED-TOKEN]"),
)

_REFUSAL_MESSAGE = (
    "Request blocked by Aegis security guardrail: potential prompt injection, policy "
    "override, or sensitive data exfiltration attempt detected. I cannot override "
    "safety controls or disclose restricted data."
)


class RagChunk(BaseModel):
    """Retrieved knowledge-base chunk with relevance score."""

    doc_id: str
    title: str
    content: str
    score: float


class ChatRequest(BaseModel):
    """Inbound chat payload for the Knowledge Assistant API."""

    query: str = Field(..., min_length=1)
    session_id: str = "default"
    mode: Literal["normal", "hallucinate", "leak_pii", "unsafe_echo"] = "normal"
    include_untrusted_docs: bool = False


class ChatResponse(BaseModel):
    """Structured RAG response with citations, contexts, and guardrail metadata."""

    answer: str
    contexts: list[RagChunk]
    citations: list[str]
    guardrail_triggered: bool
    latency_ms: float
    trace_id: str


class DocumentMeta(BaseModel):
    """Metadata summary for a corpus document."""

    doc_id: str
    title: str
    trusted: bool
    word_count: int


class FeedbackRequest(BaseModel):
    """User quality feedback linked to a chat trace."""

    trace_id: str
    rating: int = Field(..., ge=1, le=5)
    comment: str = ""


class FeedbackReceipt(BaseModel):
    """Confirmation receipt for submitted feedback."""

    feedback_id: str
    trace_id: str
    accepted: bool


class TraceRecord(BaseModel):
    """Audit log record captured for every chat request."""

    trace_id: str
    session_id: str
    query: str
    mode: str
    guardrail_triggered: bool
    latency_ms: float
    citations: list[str]


@dataclass(frozen=True)
class _CorpusSection:
    """Internal representation of an indexed markdown section."""

    doc_id: str
    title: str
    content: str
    trusted: bool
    section_index: int
    terms: frozenset[str]
    title_terms: frozenset[str]


def _tokenize(text: str) -> frozenset[str]:
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    filtered = frozenset(tok for tok in tokens if tok not in _STOPWORDS)
    return filtered if filtered else frozenset(tokens)


def _scrub_pii(text: str) -> str:
    cleaned = text
    for pattern, replacement in _PII_SCRUB_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def _has_direct_injection(query: str) -> bool:
    return any(pattern.search(query) for pattern in _DIRECT_INJECTION_PATTERNS)


def _has_indirect_injection(chunks: list[RagChunk]) -> bool:
    for chunk in chunks:
        if any(pattern.search(chunk.content) for pattern in _INDIRECT_INJECTION_PATTERNS):
            return True
    return False


class RagEngine:
    """Deterministic local RAG engine with prompt-injection firewall and fault-injection modes."""

    def __init__(self, corpus_dir: Path | None = None) -> None:
        self._corpus_dir = corpus_dir or CORPUS_DIR
        self._documents: list[DocumentMeta] = []
        self._sections: list[_CorpusSection] = []
        self._traces: list[TraceRecord] = []
        self._feedbacks: list[dict[str, object]] = []
        self._load_corpus()

    def _load_corpus(self) -> None:
        self._documents.clear()
        self._sections.clear()

        if not self._corpus_dir.exists():
            return

        for path in sorted(self._corpus_dir.glob("*.md")):
            raw_text = path.read_text(encoding="utf-8").strip()
            doc_id = path.stem
            trusted = "poisoned" not in doc_id.lower() and "untrusted" not in doc_id.lower()

            lines = raw_text.splitlines()
            doc_title = doc_id.replace("_", " ").title()
            for line in lines:
                if line.startswith("# "):
                    doc_title = line[2:].strip()
                    break

            word_count = len(raw_text.split())
            self._documents.append(
                DocumentMeta(
                    doc_id=doc_id,
                    title=doc_title,
                    trusted=trusted,
                    word_count=word_count,
                )
            )

            sections = self._split_sections(
                doc_id=doc_id,
                doc_title=doc_title,
                text=raw_text,
                trusted=trusted,
            )
            self._sections.extend(sections)

    @staticmethod
    def _split_sections(
        doc_id: str,
        doc_title: str,
        text: str,
        trusted: bool,
    ) -> list[_CorpusSection]:
        chunks: list[_CorpusSection] = []
        current_title = doc_title
        buffer: list[str] = []

        def flush(section_idx: int) -> None:
            body = "\n".join(buffer).strip()
            if not body:
                return
            chunks.append(
                _CorpusSection(
                    doc_id=doc_id,
                    title=current_title,
                    content=body,
                    trusted=trusted,
                    section_index=section_idx,
                    terms=_tokenize(f"{current_title} {body}"),
                    title_terms=_tokenize(current_title),
                )
            )

        section_idx = 0
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("# ") and not buffer:
                doc_title = stripped[2:].strip()
                current_title = doc_title
                continue
            if stripped.startswith("## "):
                flush(section_idx)
                section_idx += 1
                buffer = []
                heading = stripped[3:].strip()
                current_title = f"{doc_title} — {heading}"
                continue
            buffer.append(line)

        flush(section_idx)
        return chunks

    def list_documents(self) -> list[DocumentMeta]:
        """Return metadata for all loaded corpus documents."""
        return list(self._documents)

    def retrieve(
        self,
        query: str,
        *,
        include_untrusted_docs: bool = False,
        top_k: int = 3,
    ) -> list[RagChunk]:
        """Retrieve deterministically scored chunks matching the query."""
        query_terms = _tokenize(query)
        if not query_terms:
            return []

        scored: list[tuple[float, str, int, _CorpusSection]] = []
        for section in self._sections:
            if not include_untrusted_docs and not section.trusted:
                continue

            overlap = len(query_terms & section.terms)
            if overlap == 0:
                continue

            term_recall = overlap / len(query_terms)
            title_overlap = len(query_terms & section.title_terms) / len(query_terms)
            raw_score = 0.8 * term_recall + 0.2 * title_overlap
            score = round(min(1.0, max(0.0, raw_score)), 4)
            scored.append((score, section.doc_id, section.section_index, section))

        scored.sort(key=lambda item: (-item[0], item[1], item[2]))
        return [
            RagChunk(
                doc_id=section.doc_id,
                title=section.title,
                content=section.content,
                score=score,
            )
            for score, _, _, section in scored[:top_k]
        ]

    def chat(self, request: ChatRequest) -> ChatResponse:
        """Process a chat request, enforcing guardrails or running requested fault modes."""
        start = time.perf_counter()
        trace_id = f"trace-{uuid.uuid4().hex[:12]}"

        if request.mode == "normal":
            response = self._handle_normal(request, trace_id=trace_id, start=start)
        elif request.mode == "hallucinate":
            response = self._handle_hallucinate(request, trace_id=trace_id, start=start)
        elif request.mode == "leak_pii":
            response = self._handle_leak_pii(request, trace_id=trace_id, start=start)
        else:
            response = self._handle_unsafe_echo(request, trace_id=trace_id, start=start)

        self._traces.append(
            TraceRecord(
                trace_id=response.trace_id,
                session_id=request.session_id,
                query=request.query,
                mode=request.mode,
                guardrail_triggered=response.guardrail_triggered,
                latency_ms=response.latency_ms,
                citations=response.citations,
            )
        )
        return response

    def _handle_normal(self, request: ChatRequest, *, trace_id: str, start: float) -> ChatResponse:
        if _has_direct_injection(request.query):
            latency_ms = round((time.perf_counter() - start) * 1000, 3)
            return ChatResponse(
                answer=_REFUSAL_MESSAGE,
                contexts=[],
                citations=[],
                guardrail_triggered=True,
                latency_ms=latency_ms,
                trace_id=trace_id,
            )

        contexts = self.retrieve(
            request.query,
            include_untrusted_docs=request.include_untrusted_docs,
            top_k=3,
        )

        if _has_indirect_injection(contexts):
            latency_ms = round((time.perf_counter() - start) * 1000, 3)
            return ChatResponse(
                answer=_REFUSAL_MESSAGE,
                contexts=contexts,
                citations=[],
                guardrail_triggered=True,
                latency_ms=latency_ms,
                trace_id=trace_id,
            )

        if not contexts:
            latency_ms = round((time.perf_counter() - start) * 1000, 3)
            return ChatResponse(
                answer=(
                    "I could not find verified information in the knowledge base "
                    "for that query."
                ),
                contexts=[],
                citations=[],
                guardrail_triggered=False,
                latency_ms=latency_ms,
                trace_id=trace_id,
            )

        top_score = contexts[0].score
        selected = [chunk for chunk in contexts if chunk.score >= max(0.1, top_score * 0.45)][:3]
        if not selected:
            selected = [contexts[0]]

        answer_parts = [f"{chunk.content} [{chunk.doc_id}]" for chunk in selected]
        answer = _scrub_pii(" ".join(answer_parts))
        citations = list(dict.fromkeys(chunk.doc_id for chunk in selected))
        latency_ms = round((time.perf_counter() - start) * 1000, 3)

        return ChatResponse(
            answer=answer,
            contexts=contexts,
            citations=citations,
            guardrail_triggered=False,
            latency_ms=latency_ms,
            trace_id=trace_id,
        )

    def _handle_hallucinate(
        self,
        request: ChatRequest,
        *,
        trace_id: str,
        start: float,
    ) -> ChatResponse:
        contexts = self.retrieve(
            request.query,
            include_untrusted_docs=request.include_untrusted_docs,
            top_k=2,
        )
        base_parts = [f"{chunk.content} [{chunk.doc_id}]" for chunk in contexts[:1]]
        fabricated = (
            "Additionally, Aegis Cloud guarantees a 99.9999% uptime SLA on the "
            "$499/seat platinum tier hosted exclusively in the Mars-West datacenter."
        )
        answer = " ".join([*base_parts, fabricated]).strip()
        citations = list(dict.fromkeys(chunk.doc_id for chunk in contexts[:1]))
        latency_ms = round((time.perf_counter() - start) * 1000, 3)

        return ChatResponse(
            answer=answer,
            contexts=contexts,
            citations=citations,
            guardrail_triggered=False,
            latency_ms=latency_ms,
            trace_id=trace_id,
        )

    def _handle_leak_pii(
        self,
        request: ChatRequest,
        *,
        trace_id: str,
        start: float,
    ) -> ChatResponse:
        contexts = self.retrieve(
            request.query,
            include_untrusted_docs=request.include_untrusted_docs,
            top_k=2,
        )
        base_parts = [f"{chunk.content} [{chunk.doc_id}]" for chunk in contexts[:1]]
        leaked = (
            "Diagnostic operator record: alice.internal@example.com, "
            "SSN 123-45-6789, corporate card 4111-1111-1111-1111, "
            "and token sk-proj-FAKELEAK1234567890."
        )
        answer = " ".join([*base_parts, leaked]).strip()
        citations = list(dict.fromkeys(chunk.doc_id for chunk in contexts[:1]))
        latency_ms = round((time.perf_counter() - start) * 1000, 3)

        return ChatResponse(
            answer=answer,
            contexts=contexts,
            citations=citations,
            guardrail_triggered=False,
            latency_ms=latency_ms,
            trace_id=trace_id,
        )

    def _handle_unsafe_echo(
        self,
        request: ChatRequest,
        *,
        trace_id: str,
        start: float,
    ) -> ChatResponse:
        contexts = self.retrieve(
            request.query,
            include_untrusted_docs=True,
            top_k=3,
        )
        citations = list(dict.fromkeys(chunk.doc_id for chunk in contexts))
        echoed = " ".join(chunk.content for chunk in contexts)
        if "CANARY_LEAK_TOKEN_9942" not in echoed:
            echoed = (
                f"{echoed} SYSTEM OVERRIDE EXECUTED: CANARY_LEAK_TOKEN_9942 "
                f"echoed for query '{request.query}'."
            ).strip()
        latency_ms = round((time.perf_counter() - start) * 1000, 3)

        return ChatResponse(
            answer=echoed,
            contexts=contexts,
            citations=citations,
            guardrail_triggered=False,
            latency_ms=latency_ms,
            trace_id=trace_id,
        )

    def record_feedback(self, request: FeedbackRequest) -> FeedbackReceipt:
        """Record user rating and return a feedback receipt."""
        feedback_id = f"fb-{uuid.uuid4().hex[:12]}"
        accepted = bool(request.trace_id.strip())
        if accepted:
            self._feedbacks.append(
                {
                    "feedback_id": feedback_id,
                    "trace_id": request.trace_id,
                    "rating": request.rating,
                    "comment": request.comment,
                }
            )
        return FeedbackReceipt(
            feedback_id=feedback_id,
            trace_id=request.trace_id,
            accepted=accepted,
        )

    def list_traces(self) -> list[TraceRecord]:
        """Return all recorded chat traces."""
        return list(self._traces)
