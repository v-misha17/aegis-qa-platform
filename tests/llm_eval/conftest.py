"""Config-driven fixtures for the llm_eval test suite (DeepEval, Ragas, LangSmith)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from deepeval.models import DeepEvalBaseLLM
from ragas.embeddings.base import BaseRagasEmbeddings
from ragas.llms.base import BaseRagasLLM

from aegis_qa.config import AegisConfig
from aegis_qa.llm.local_judge import get_deepeval_model, get_ragas_llm_and_embeddings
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
def deepeval_judge(aegis_config: AegisConfig) -> DeepEvalBaseLLM | str:
    """Provide the configured DeepEval judge (deterministic offline or live model)."""
    return get_deepeval_model(aegis_config.llm.mode, aegis_config.llm.model_name)


@pytest.fixture(scope="session")
def ragas_llm_and_embeddings(
    aegis_config: AegisConfig,
) -> tuple[BaseRagasLLM, BaseRagasEmbeddings]:
    """Provide the configured Ragas LLM and embeddings adapters."""
    return get_ragas_llm_and_embeddings(aegis_config.llm.mode, aegis_config.llm.model_name)


@pytest.fixture(scope="session")
def ragas_llm(
    ragas_llm_and_embeddings: tuple[BaseRagasLLM, BaseRagasEmbeddings],
) -> BaseRagasLLM:
    """Provide the configured Ragas LLM adapter."""
    return ragas_llm_and_embeddings[0]


@pytest.fixture(scope="session")
def ragas_embeddings(
    ragas_llm_and_embeddings: tuple[BaseRagasLLM, BaseRagasEmbeddings],
) -> BaseRagasEmbeddings:
    """Provide the configured Ragas embeddings adapter."""
    return ragas_llm_and_embeddings[1]
