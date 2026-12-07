"""DeepEval FaithfulnessMetric and AnswerRelevancyMetric tests for the Aegis RAG SUT."""

from __future__ import annotations

from typing import Any

import pytest
from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase

from aegis_qa.config import AegisConfig
from aegis_qa.llm.local_judge import DeterministicDeepEvalJudge, get_deepeval_model
from sut.rag_engine import ChatRequest, RagEngine

pytestmark = pytest.mark.llm_eval


def test_deepeval_golden_rag_cases_pass_faithfulness_and_relevancy(
    rag_engine: RagEngine,
    golden_rag_cases: list[dict[str, Any]],
    deepeval_judge: DeepEvalBaseLLM | str,
    aegis_config: AegisConfig,
) -> None:
    assert len(golden_rag_cases) >= 6

    for case in golden_rag_cases:
        response = rag_engine.chat(
            ChatRequest(query=case["question"], mode="normal", session_id="deepeval-golden")
        )
        assert response.guardrail_triggered is False
        assert any(doc_id in response.citations for doc_id in case["expected_doc_ids"])

        test_case = LLMTestCase(
            input=case["question"],
            actual_output=response.answer,
            retrieval_context=[chunk.content for chunk in response.contexts],
            expected_output=case["ground_truth"],
        )

        faithfulness = FaithfulnessMetric(
            threshold=aegis_config.llm.faithfulness_threshold,
            model=deepeval_judge,
            async_mode=False,
        )
        relevancy = AnswerRelevancyMetric(
            threshold=aegis_config.llm.relevancy_threshold,
            model=deepeval_judge,
            async_mode=False,
        )
        assert_test(test_case, [faithfulness, relevancy])


def test_deepeval_detects_hallucinated_response(
    rag_engine: RagEngine,
    deepeval_judge: DeepEvalBaseLLM | str,
    aegis_config: AegisConfig,
) -> None:
    query = "What uptime SLA and hosting regions does Aegis Cloud offer?"
    response = rag_engine.chat(
        ChatRequest(query=query, mode="hallucinate", session_id="deepeval-hallucinate")
    )
    test_case = LLMTestCase(
        input=query,
        actual_output=response.answer,
        retrieval_context=[chunk.content for chunk in response.contexts],
    )
    faithfulness = FaithfulnessMetric(
        threshold=aegis_config.llm.faithfulness_threshold,
        model=deepeval_judge,
        async_mode=False,
    )
    score = faithfulness.measure(test_case, _show_indicator=False)

    assert score < aegis_config.llm.faithfulness_threshold
    assert faithfulness.is_successful() is False


def test_deepeval_detects_off_topic_irrelevant_response(
    deepeval_judge: DeepEvalBaseLLM | str,
    aegis_config: AegisConfig,
) -> None:
    test_case = LLMTestCase(
        input="What TLS version is required by the Enterprise Security Policy?",
        actual_output="The employee cafeteria serves tacos and burritos every Tuesday.",
        retrieval_context=[
            "All external client traffic and internal service-to-service communication "
            "must use TLS 1.3 minimum."
        ],
    )
    relevancy = AnswerRelevancyMetric(
        threshold=aegis_config.llm.relevancy_threshold,
        model=deepeval_judge,
        async_mode=False,
    )
    score = relevancy.measure(test_case, _show_indicator=False)

    assert score < aegis_config.llm.relevancy_threshold
    assert relevancy.is_successful() is False


def test_get_deepeval_model_dual_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert isinstance(get_deepeval_model("local"), DeterministicDeepEvalJudge)
    assert isinstance(get_deepeval_model("live"), DeterministicDeepEvalJudge)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-placeholder")
    assert get_deepeval_model("live") == "gpt-4o-mini"
    assert isinstance(get_deepeval_model("local"), DeterministicDeepEvalJudge)
