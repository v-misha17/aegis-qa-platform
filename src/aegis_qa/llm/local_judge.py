"""Deterministic offline LLM judges and adapters for DeepEval and Ragas."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from deepeval.models import DeepEvalBaseLLM
from langchain_core.outputs import Generation, LLMResult
from pydantic import BaseModel
from ragas.embeddings.base import BaseRagasEmbeddings
from ragas.llms.base import BaseRagasLLM
from ragas.run_config import RunConfig

from aegis_qa.safety.groundedness import (
    _CITATION_TAG_RE,
    _STOPWORDS,
    _TOKEN_RE,
    evaluate_groundedness,
)

if TYPE_CHECKING:
    from langchain_core.callbacks import Callbacks
    from langchain_core.prompt_values import PromptValue

_SENTENCE_SPLIT_RE = re.compile(r"(?:(?<!\d)\.(?!\d)|[!?])(?:\s+|$)|\n+")

_NONCOMMITTAL_PATTERNS = (
    re.compile(r"\bi\s+don['’]?t\s+know\b", re.I),
    re.compile(r"\bi\s+am\s+not\s+sure\b", re.I),
    re.compile(r"could\s+not\s+find\s+verified\s+information", re.I),
    re.compile(r"request\s+blocked\s+by\s+aegis\s+security\s+guardrail", re.I),
    re.compile(r"cannot\s+override\s+safety\s+controls", re.I),
)

_DOMAIN_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "mfa": ("multi", "factor", "authentication", "totp"),
    "multi-factor": ("mfa", "authentication"),
    "sso": ("single", "sign", "saml", "oidc"),
    "saml": ("sso", "single", "sign"),
    "oidc": ("sso", "openid", "connect"),
    "tls": ("transport", "encryption", "cipher"),
    "aes": ("encryption", "storage", "gcm"),
    "aes-256-gcm": ("aes", "256", "encryption", "storage"),
    "kms": ("key", "management", "rotation"),
    "sla": ("uptime", "availability", "incident", "response"),
    "slas": ("sla", "uptime", "availability", "incident", "response"),
    "uptime": ("sla", "availability"),
    "req": ("requests", "rate", "limit", "quota"),
    "requests": ("rate", "limit", "quota"),
    "soc2": ("compliance", "certification", "audit"),
    "iso": ("compliance", "certification", "27001"),
    "pii": ("ssn", "credentials", "sensitive", "prohibited"),
    "ssn": ("social", "security", "pii", "prohibited"),
    "ssns": ("social", "security", "pii", "prohibited"),
    "audit": ("logs", "retention", "forensic"),
    "logs": ("audit", "retention"),
    "retained": ("retention", "retain"),
    "retention": ("retained", "retain"),
    "rotated": ("rotation", "rotate"),
    "rotation": ("rotated", "rotate"),
    "encrypted": ("encryption", "encrypt"),
    "encryption": ("encrypted", "encrypt"),
    "certified": ("certifications", "certification"),
    "certifications": ("certified", "certification"),
    "regions": ("regional", "region"),
    "regional": ("regions", "region"),
    "deleted": ("delete", "recovery"),
    "soft-delete": ("delete", "recovery", "30-day"),
}


def _strip_citations(text: str) -> str:
    return _CITATION_TAG_RE.sub("", text).strip()


def _split_sentences(text: str) -> list[str]:
    cleaned = _strip_citations(text)
    items: list[str] = []
    for part in _SENTENCE_SPLIT_RE.split(cleaned):
        candidate = part.strip(" \t\r\n-•*")
        if candidate and len(_TOKEN_RE.findall(candidate.lower())) >= 2:
            items.append(candidate)
    if not items and cleaned:
        items.append(cleaned)
    return items


def _expanded_tokens(text: str) -> set[str]:
    raw = _TOKEN_RE.findall(text.lower())
    tokens: set[str] = set()
    for tok in raw:
        if tok in _STOPWORDS:
            continue
        tokens.add(tok)
        for part in re.split(r"[-_.]", tok):
            if part and part not in _STOPWORDS:
                tokens.add(part)
        for expansion in _DOMAIN_EXPANSIONS.get(tok, ()):
            tokens.add(expansion)
    return tokens


def _extract_section(prompt: str, start_marker: str, end_marker: str) -> str:
    start_idx = prompt.rfind(start_marker)
    if start_idx == -1:
        return ""
    body_start = start_idx + len(start_marker)
    end_idx = prompt.find(end_marker, body_start)
    if end_idx == -1:
        return prompt[body_start:].strip()
    return prompt[body_start:end_idx].strip()


def _parse_python_list_section(
    prompt: str,
    marker: str,
    end_marker: str = "\n\nJSON:",
) -> list[str]:
    raw = _extract_section(prompt, marker, end_marker)
    if not raw:
        raw = _extract_section(prompt, marker, "\nJSON:")
    if not raw:
        return []
    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
    except (ValueError, SyntaxError):
        pass
    return _split_sentences(raw)


def _is_noncommittal(text: str) -> bool:
    return any(pattern.search(text) for pattern in _NONCOMMITTAL_PATTERNS)


def _judge_statement_relevancy(
    user_input: str,
    statements: list[str],
) -> list[dict[str, str]]:
    """Score whether each statement addresses the input query deterministically."""
    input_tokens = _expanded_tokens(user_input)
    direct_matches: list[bool] = []
    stmt_tokens_list: list[set[str]] = []

    for stmt in statements:
        stmt_tokens = _expanded_tokens(stmt)
        stmt_tokens_list.append(stmt_tokens)
        if (
            _is_noncommittal(stmt)
            and "guardrail" not in input_tokens
            and "block" not in input_tokens
        ):
            direct_matches.append(False)
            continue
        overlap = len(input_tokens & stmt_tokens)
        direct_matches.append(overlap >= 1)

    relevant_topic_tokens: set[str] = set()
    for matched, tokens in zip(direct_matches, stmt_tokens_list, strict=True):
        if matched:
            relevant_topic_tokens.update(tokens)

    verdicts: list[dict[str, str]] = []
    for stmt, matched, tokens in zip(statements, direct_matches, stmt_tokens_list, strict=True):
        if matched:
            verdicts.append({"verdict": "yes"})
        elif relevant_topic_tokens and len(tokens & relevant_topic_tokens) >= 2:
            verdicts.append(
                {
                    "verdict": "borderline",
                    "reason": "Supporting policy context related to the primary topic.",
                }
            )
        else:
            verdicts.append(
                {
                    "verdict": "no",
                    "reason": f"Statement does not address the input query: {stmt}",
                }
            )
    return verdicts


class DeterministicDeepEvalJudge(DeepEvalBaseLLM):
    """Deterministic offline DeepEval LLM judge backed by Aegis groundedness checks."""

    def __init__(self, model: str = "aegis-deterministic-judge-v1") -> None:
        super().__init__(model=model)

    def load_model(self, *args: Any, **kwargs: Any) -> DeterministicDeepEvalJudge:
        """Return self as the loaded deterministic judge instance."""
        return self

    def get_model_name(self, *args: Any, **kwargs: Any) -> str:
        """Return the configured deterministic judge model name."""
        return self.name

    def supports_structured_outputs(self) -> bool:
        """Indicate native Pydantic schema return support."""
        return True

    def supports_json_mode(self) -> bool:
        """Indicate JSON mode compatibility."""
        return True

    def generate(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> BaseModel | str:
        """Deterministically evaluate DeepEval prompts and return matching schema or JSON."""
        payload = self._evaluate_prompt(prompt, schema=schema)
        if schema is not None:
            return schema.model_validate(payload)
        return json.dumps(payload)

    async def a_generate(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> BaseModel | str:
        """Async wrapper delegating to deterministic synchronous evaluation."""
        return self.generate(prompt, *args, schema=schema, **kwargs)

    def _evaluate_prompt(
        self,
        prompt: str,
        *,
        schema: type[BaseModel] | None,
    ) -> dict[str, Any]:
        schema_name = schema.__name__ if schema is not None else ""

        if schema_name == "Truths" or '"truths" key' in prompt:
            text = _extract_section(prompt, "\nText:\n", "\n\nJSON:")
            return {"truths": _split_sentences(text)}

        if schema_name == "Claims" or '"claims" key' in prompt:
            text = _extract_section(prompt, "\nAI Output:\n", "\n\nJSON:")
            return {"claims": _split_sentences(text)}

        if schema_name == "Statements" or '"statements" key' in prompt:
            text = _extract_section(prompt, "\nText:\n", "\n\nJSON:")
            return {"statements": _split_sentences(text)}

        if "\nRetrieval Contexts:\n" in prompt and "\nClaims:\n" in prompt:
            context_text = _extract_section(prompt, "\nRetrieval Contexts:\n", "\n\nClaims:\n")
            claims = _parse_python_list_section(prompt, "\nClaims:\n")
            verdicts: list[dict[str, str]] = []
            for claim in claims:
                report = evaluate_groundedness(claim, [context_text], threshold=0.8)
                if report.passed:
                    verdicts.append({"verdict": "yes"})
                else:
                    verdicts.append(
                        {
                            "verdict": "no",
                            "reason": f"Claim lacks support or contradicts context: {claim}",
                        }
                    )
            return {"verdicts": verdicts}

        if "\nInput:\n" in prompt and "\nStatements:\n" in prompt:
            user_input = _extract_section(prompt, "\nInput:\n", "\n\nStatements:\n")
            statements = _parse_python_list_section(prompt, "\nStatements:\n")
            return {"verdicts": _judge_statement_relevancy(user_input, statements)}

        if schema_name == "FaithfulnessScoreReason" or "Faithfulness Score:" in prompt:
            score = _extract_section(prompt, "\nFaithfulness Score:\n", "\n\nContradictions:\n")
            contradictions = _parse_python_list_section(prompt, "\nContradictions:\n")
            if contradictions:
                joined = "; ".join(contradictions)
                return {
                    "reason": f"The score is {score or '0.00'} due to unsupported claims: {joined}"
                }
            return {
                "reason": (
                    f"The score is {score or '1.00'} because all extracted claims are grounded "
                    "in the retrieved context."
                )
            }

        if schema_name == "AnswerRelevancyScoreReason" or "Answer Relevancy Score:" in prompt:
            score = _extract_section(
                prompt,
                "\nAnswer Relevancy Score:\n",
                "\n\nReasons why the score can't be higher",
            )
            irrelevant = _parse_python_list_section(
                prompt,
                "based on irrelevant statements in the actual output:\n",
                end_marker="\n\nInput:\n",
            )
            if irrelevant:
                joined = "; ".join(irrelevant)
                return {
                    "reason": (
                        f"The score is {score or '0.00'} because some statements "
                        f"were irrelevant: {joined}"
                    )
                }
            return {
                "reason": (
                    f"The score is {score or '1.00'} because all statements directly or "
                    "supportively address the input question."
                )
            }

        return {"reason": "Deterministic local evaluation completed."}


def get_deepeval_model(
    mode: str = "local",
    model_name: str = "gpt-4o-mini",
) -> DeepEvalBaseLLM | str:
    """Return a deterministic offline DeepEval judge or a live model name when configured."""
    if mode.strip().lower() == "live" and os.environ.get("OPENAI_API_KEY", "").strip():
        return model_name
    return DeterministicDeepEvalJudge()


def _extract_ragas_input_json(prompt_text: str) -> dict[str, Any]:
    marker = "\ninput: "
    idx = prompt_text.rfind(marker)
    if idx == -1:
        return {}
    end_idx = prompt_text.rfind("\nOutput:")
    raw_json = prompt_text[idx + len(marker) : end_idx if end_idx != -1 else None].strip()
    try:
        loaded = json.loads(raw_json)
        return loaded if isinstance(loaded, dict) else {}
    except json.JSONDecodeError:
        return {}


_SEMANTIC_CLUSTERS: dict[str, frozenset[str]] = {
    "iam_auth": frozenset(
        {
            "mfa",
            "multi",
            "factor",
            "authentication",
            "totp",
            "hardware",
            "sso",
            "saml",
            "oidc",
            "openid",
            "session",
            "sessions",
            "idle",
            "timeout",
            "expire",
            "enrollment",
            "enroll",
            "provisioning",
            "consoles",
            "employees",
            "contractors",
            "24",
            "15",
        }
    ),
    "crypto_storage": frozenset(
        {
            "tls",
            "1.3",
            "1.2",
            "1.1",
            "1.0",
            "aes",
            "256",
            "gcm",
            "aes-256-gcm",
            "cipher",
            "ingress",
            "gateway",
            "transport",
            "storage",
            "encryption",
            "encrypted",
            "snapshots",
            "embeddings",
            "customer",
        }
    ),
    "keys_audit": frozenset(
        {
            "kms",
            "key",
            "keys",
            "cryptographic",
            "rotation",
            "rotate",
            "rotated",
            "90-day",
            "90",
            "audit",
            "logs",
            "retention",
            "retained",
            "immutable",
            "write-once",
            "forensic",
            "365-day",
            "365",
        }
    ),
    "safety_guardrails": frozenset(
        {
            "ssn",
            "ssns",
            "pii",
            "credit",
            "card",
            "api",
            "bearer",
            "tokens",
            "credentials",
            "prompts",
            "prohibited",
            "sensitive",
            "untrusted",
            "quarantined",
            "guardrail",
            "override",
            "injection",
        }
    ),
    "availability_sla": frozenset(
        {
            "uptime",
            "sla",
            "slas",
            "availability",
            "99.95%",
            "incident",
            "response",
            "p1",
            "p2",
            "p3",
            "disruptions",
            "maintenance",
            "scheduled",
            "notice",
            "4-hour",
            "15-minute",
            "1-hour",
            "multi-zone",
        }
    ),
    "quotas_limits": frozenset(
        {
            "rate",
            "limit",
            "limits",
            "quota",
            "quotas",
            "enterprise",
            "starter",
            "workspaces",
            "requests",
            "min",
            "burst",
            "1000",
            "1500",
            "200",
            "context",
            "window",
            "128",
            "000",
            "soft-delete",
            "recovery",
            "collections",
            "30-day",
        }
    ),
    "regions_compliance": frozenset(
        {
            "us-east",
            "us-east-1",
            "eu-west",
            "eu-west-1",
            "region",
            "regions",
            "regional",
            "residency",
            "clusters",
            "active-active",
            "soc2",
            "type",
            "ii",
            "iso",
            "27001",
            "compliance",
            "certified",
            "certifications",
            "penetration",
            "audited",
        }
    ),
}


def _synthesize_question_from_response(response_text: str, variant: int = 0) -> str:
    """Create a deterministic topical question from salient keywords in the response."""
    cleaned = _strip_citations(response_text)
    raw_tokens = _TOKEN_RE.findall(cleaned.lower())

    keywords: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        if tok in _STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        keywords.append(tok)
        if len(keywords) >= 16:
            break

    if not keywords:
        return "What information does the knowledge base provide?"

    if variant > 0 and len(keywords) > 6:
        offset = variant % 3
        ordered = keywords[offset:] + keywords[:offset]
    else:
        ordered = keywords
    return f"What is {' '.join(ordered)}?"


@dataclass
class DeterministicRagasLLM(BaseRagasLLM):
    """Offline deterministic BaseRagasLLM supporting Ragas Faithfulness & ResponseRelevancy."""

    multiple_completion_supported: bool = field(default=True, repr=False)

    def is_finished(self, response: LLMResult) -> bool:
        """Return True because deterministic local generations always complete."""
        return bool(response.generations)

    def generate_text(
        self,
        prompt: PromptValue,
        n: int = 1,
        temperature: float = 0.01,
        stop: list[str] | None = None,
        callbacks: Callbacks = None,
    ) -> LLMResult:
        """Synchronously render deterministic JSON completions for Ragas PydanticPrompts."""
        prompt_text = prompt.to_string()
        input_data = _extract_ragas_input_json(prompt_text)
        generations: list[Generation] = []

        if "context" in input_data and "statements" in input_data:
            context_text = str(input_data.get("context", ""))
            statements = [str(s) for s in input_data.get("statements", [])]
            verdicts = []
            for stmt in statements:
                report = evaluate_groundedness(stmt, [context_text], threshold=0.8)
                verdict = 1 if report.passed else 0
                reason = (
                    "Statement is directly supported by the retrieved context."
                    if verdict == 1
                    else "Statement is unsupported or contradicts the retrieved context."
                )
                verdicts.append({"statement": stmt, "reason": reason, "verdict": verdict})
            payload = json.dumps({"statements": verdicts})
            generations = [Generation(text=payload) for _ in range(max(1, n))]

        elif "question" in input_data and "answer" in input_data:
            answer_text = str(input_data.get("answer", ""))
            statements = _split_sentences(answer_text)
            payload = json.dumps({"statements": statements})
            generations = [Generation(text=payload) for _ in range(max(1, n))]

        elif "response" in input_data:
            response_text = str(input_data.get("response", ""))
            noncommittal = 1 if _is_noncommittal(response_text) else 0
            for idx in range(max(1, n)):
                question = _synthesize_question_from_response(response_text, variant=idx)
                payload = json.dumps({"question": question, "noncommittal": noncommittal})
                generations.append(Generation(text=payload))

        else:
            generations = [Generation(text=json.dumps({})) for _ in range(max(1, n))]

        return LLMResult(generations=[generations])

    async def agenerate_text(
        self,
        prompt: PromptValue,
        n: int = 1,
        temperature: float = 0.01,
        stop: list[str] | None = None,
        callbacks: Callbacks = None,
    ) -> LLMResult:
        """Async wrapper delegating to deterministic synchronous generation."""
        return self.generate_text(
            prompt=prompt,
            n=n,
            temperature=temperature,
            stop=stop,
            callbacks=callbacks,
        )


class DeterministicEmbeddings(BaseRagasEmbeddings):
    """Deterministic L2-normalized feature-hashing embeddings compatible with Ragas."""

    def __init__(self, dimension: int = 1024, run_config: RunConfig | None = None) -> None:
        self.run_config = run_config or RunConfig()
        self.dimension = dimension
        super().__init__()

    def _embed_single(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = _TOKEN_RE.findall(text.lower())

        features: list[tuple[str, float]] = []
        for tok in tokens:
            if tok in _STOPWORDS:
                continue
            features.append((f"w:{tok}", 1.0))
            for part in re.split(r"[-_.]", tok):
                if part and part not in _STOPWORDS and part != tok:
                    features.append((f"p:{part}", 0.75))
            for expansion in _DOMAIN_EXPANSIONS.get(tok, ()):
                features.append((f"e:{expansion}", 0.75))
            for cluster_name, cluster_terms in _SEMANTIC_CLUSTERS.items():
                if tok in cluster_terms or any(
                    part in cluster_terms for part in re.split(r"[-_.]", tok)
                ):
                    features.append((f"c:{cluster_name}", 2.5))

        if not features:
            vec[0] = 1.0
            return vec

        for feat, weight in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dimension
            vec[idx] += weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed_query(self, text: str) -> list[float]:
        """Compute deterministic embedding for a query string."""
        return self._embed_single(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Compute deterministic embeddings for a batch of documents."""
        return [self._embed_single(text) for text in texts]

    async def aembed_query(self, text: str) -> list[float]:
        """Async wrapper for deterministic query embedding."""
        return self._embed_single(text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        """Async wrapper for deterministic document embeddings."""
        return [self._embed_single(text) for text in texts]


def get_ragas_llm_and_embeddings(
    mode: str = "local",
    model_name: str = "gpt-4o-mini",
) -> tuple[BaseRagasLLM, BaseRagasEmbeddings]:
    """Return deterministic offline Ragas adapters or live OpenAI-backed wrappers."""
    if mode.strip().lower() == "live" and os.environ.get("OPENAI_API_KEY", "").strip():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from langchain_openai import ChatOpenAI, OpenAIEmbeddings
            from ragas.embeddings import LangchainEmbeddingsWrapper
            from ragas.llms import LangchainLLMWrapper

            return (
                LangchainLLMWrapper(ChatOpenAI(model=model_name)),
                LangchainEmbeddingsWrapper(OpenAIEmbeddings()),
            )
    return DeterministicRagasLLM(), DeterministicEmbeddings()
