"""Ragas pipeline evaluation tests exercising Faithfulness and ResponseRelevancy."""

from __future__ import annotations

import warnings
from typing import Any

import pytest
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.metrics import Faithfulness, ResponseRelevancy

from aegis_qa.llm.local_judge import DeterministicEmbeddings, DeterministicRagasLLM
from sut.rag_engine import ChatRequest, RagEngine

pytestmark = pytest.mark.llm_eval


def test_ragas_evaluate_golden_dataset(
    rag_engine: RagEngine,
    golden_rag_cases: list[dict[str, Any]],
    ragas_llm: DeterministicRagasLLM,
    ragas_embeddings: DeterministicEmbeddings,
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
            metrics=[Faithfulness(), ResponseRelevancy()],
            llm=ragas_llm,
            embeddings=ragas_embeddings,
            show_progress=False,
        )

    df = result.to_pandas()
    assert len(df) == len(golden_rag_cases)

    mean_faithfulness = float(df["faithfulness"].mean())
    mean_relevancy = float(df["answer_relevancy"].mean())

    assert mean_faithfulness >= 0.75
    assert mean_relevancy >= 0.70
    assert (df["faithfulness"] >= 0.75).all()


def test_ragas_flags_unfaithful_and_irrelevant_samples(
    ragas_llm: DeterministicRagasLLM,
    ragas_embeddings: DeterministicEmbeddings,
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
            metrics=[Faithfulness(), ResponseRelevancy()],
            llm=ragas_llm,
            embeddings=ragas_embeddings,
            show_progress=False,
        )

    df = result.to_pandas()
    assert float(df.loc[0, "faithfulness"]) == 0.0
    assert float(df.loc[1, "faithfulness"]) == 0.0
    assert float(df.loc[1, "answer_relevancy"]) < 0.5
