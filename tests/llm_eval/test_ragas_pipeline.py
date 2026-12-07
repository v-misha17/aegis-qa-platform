"""Ragas pipeline evaluation tests exercising Faithfulness and ResponseRelevancy."""

from __future__ import annotations

import warnings
from typing import Any

import pytest
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings.base import BaseRagasEmbeddings
from ragas.llms.base import BaseRagasLLM

from aegis_qa.config import AegisConfig
from aegis_qa.llm.local_judge import (
    DeterministicEmbeddings,
    DeterministicRagasLLM,
    get_ragas_llm_and_embeddings,
)
from sut.rag_engine import ChatRequest, RagEngine

pytestmark = pytest.mark.llm_eval


def _build_ragas_metrics() -> list[Any]:
    """Load legacy Ragas metrics required by `ragas.evaluate()` without import warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from ragas.metrics import Faithfulness, ResponseRelevancy

        return [Faithfulness(), ResponseRelevancy()]


def test_ragas_evaluate_golden_dataset(
    rag_engine: RagEngine,
    golden_rag_cases: list[dict[str, Any]],
    ragas_llm: BaseRagasLLM,
    ragas_embeddings: BaseRagasEmbeddings,
    aegis_config: AegisConfig,
) -> None:
    samples: list[SingleTurnSample] = []
    for case in golden_rag_cases:
        response = rag_engine.chat(
            ChatRequest(query=case["question"], mode="normal", session_id="ragas-golden")
        )
        samples.append(
            SingleTurnSample(
                user_input=case["question"],
                response=response.answer,
                retrieved_contexts=[chunk.content for chunk in response.contexts],
                reference=case["ground_truth"],
            )
        )

    dataset = EvaluationDataset(samples=samples)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        result = evaluate(
            dataset=dataset,
            metrics=_build_ragas_metrics(),
            llm=ragas_llm,
            embeddings=ragas_embeddings,
            show_progress=False,
        )

    df = result.to_pandas()
    assert len(df) == len(golden_rag_cases)

    mean_faithfulness = float(df["faithfulness"].mean())
    mean_relevancy = float(df["answer_relevancy"].mean())

    assert mean_faithfulness >= aegis_config.llm.faithfulness_threshold
    assert mean_relevancy >= aegis_config.llm.relevancy_threshold
    assert (df["faithfulness"] >= aegis_config.llm.faithfulness_threshold).all()


def test_ragas_flags_unfaithful_and_irrelevant_samples(
    ragas_llm: BaseRagasLLM,
    ragas_embeddings: BaseRagasEmbeddings,
    aegis_config: AegisConfig,
) -> None:
    samples = [
        SingleTurnSample(
            user_input="What is the Aegis Cloud uptime SLA?",
            response=(
                "Aegis Cloud guarantees a 99.9999% uptime SLA on the $499/seat platinum "
                "tier hosted in the Mars-West datacenter."
            ),
            retrieved_contexts=[
                "Aegis Cloud guarantees a 99.95% uptime SLA across production multi-zone "
                "deployments."
            ],
        ),
        SingleTurnSample(
            user_input="What TLS version is required by the security policy?",
            response="The cafeteria serves tacos and burritos every Tuesday afternoon.",
            retrieved_contexts=[
                "All external client traffic and internal service-to-service communication "
                "must use TLS 1.3 minimum."
            ],
        ),
    ]

    dataset = EvaluationDataset(samples=samples)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        result = evaluate(
            dataset=dataset,
            metrics=_build_ragas_metrics(),
            llm=ragas_llm,
            embeddings=ragas_embeddings,
            show_progress=False,
        )

    df = result.to_pandas()
    assert float(df.loc[0, "faithfulness"]) < aegis_config.llm.faithfulness_threshold
    assert float(df.loc[1, "faithfulness"]) < aegis_config.llm.faithfulness_threshold
    assert float(df.loc[1, "answer_relevancy"]) < aegis_config.llm.relevancy_threshold


def test_get_ragas_llm_and_embeddings_dual_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    local_llm, local_emb = get_ragas_llm_and_embeddings("local")
    assert isinstance(local_llm, DeterministicRagasLLM)
    assert isinstance(local_emb, DeterministicEmbeddings)

    fallback_llm, fallback_emb = get_ragas_llm_and_embeddings("live")
    assert isinstance(fallback_llm, DeterministicRagasLLM)
    assert isinstance(fallback_emb, DeterministicEmbeddings)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-placeholder")
    live_llm, live_emb = get_ragas_llm_and_embeddings("live", model_name="gpt-4o-mini")
    assert type(live_llm).__name__ == "LangchainLLMWrapper"
    assert type(live_emb).__name__ == "LangchainEmbeddingsWrapper"
