"""Local fixtures for the llm_eval test suite (DeepEval, Ragas, LangSmith)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from aegis_qa.llm.local_judge import (
    DeterministicDeepEvalJudge,
    DeterministicEmbeddings,
    DeterministicRagasLLM,
)
from sut.rag_engine import RagEngine

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DATASET_PATH = REPO_ROOT / "evals" / "datasets" / "rag_golden.jsonl"


@pytest.fixture(scope="session")
def golden_dataset_path() -> Path:
    """Return the path to the golden RAG JSONL dataset."""
    return GOLDEN_DATASET_PATH


@pytest.fixture(scope="session")
def golden_rag_cases() -> list[dict[str, Any]]:
    """Load golden RAG Q&A, ground-truth, and expected-context records."""
    return [
        json.loads(line)
        for line in GOLDEN_DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@pytest.fixture(scope="session")
def rag_engine() -> RagEngine:
    """Provide an initialized deterministic RagEngine instance."""
    return RagEngine()


@pytest.fixture(scope="session")
def deepeval_judge() -> DeterministicDeepEvalJudge:
    """Provide the offline deterministic DeepEval judge."""
    return DeterministicDeepEvalJudge()


@pytest.fixture(scope="session")
def ragas_llm() -> DeterministicRagasLLM:
    """Provide the offline deterministic Ragas LLM adapter."""
    return DeterministicRagasLLM()


@pytest.fixture(scope="session")
def ragas_embeddings() -> DeterministicEmbeddings:
    """Provide the offline deterministic Ragas embeddings adapter."""
    return DeterministicEmbeddings()
