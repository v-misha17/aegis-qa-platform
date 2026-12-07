"""LangSmith / LocalTraceStore experiment evaluation and trace persistence tests."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from aegis_qa.config import AegisConfig
from aegis_qa.llm.langsmith_eval import ExperimentReport, LangSmithEvaluator
from aegis_qa.safety.groundedness import evaluate_groundedness
from sut.rag_engine import ChatRequest, RagEngine

pytestmark = pytest.mark.llm_eval


def _make_groundedness_evaluator(threshold: float) -> Callable[..., dict[str, Any]]:
    def _groundedness_evaluator(
        inputs: dict[str, Any],
        outputs: dict[str, Any],
        reference_outputs: dict[str, Any],
    ) -> dict[str, Any]:
        report = evaluate_groundedness(
            str(outputs.get("answer", "")),
            [str(c) for c in outputs.get("contexts", [])],
            threshold=threshold,
        )
        return {
            "key": "groundedness",
            "score": report.score,
            "comment": (
                f"supported={len(report.supported_claims)}, "
                f"unsupported={len(report.unsupported_claims)}"
            ),
        }

    return _groundedness_evaluator


def _keyword_recall_evaluator(
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> dict[str, Any]:
    keywords = [str(k) for k in reference_outputs.get("expected_keywords", [])]
    answer_lower = str(outputs.get("answer", "")).lower()
    if not keywords:
        return {"key": "keyword_recall", "score": 1.0}
    hits = sum(1 for kw in keywords if kw.lower() in answer_lower)
    return {"key": "keyword_recall", "score": round(hits / len(keywords), 4)}


def _citation_match_evaluator(
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> dict[str, Any]:
    expected_docs = set(reference_outputs.get("expected_doc_ids", []))
    actual_docs = set(outputs.get("citations", []))
    matched = 1.0 if (not expected_docs or bool(expected_docs & actual_docs)) else 0.0
    return {"key": "citation_match", "score": matched}


def test_langsmith_local_experiment_writes_traces_and_meets_thresholds(
    rag_engine: RagEngine,
    golden_dataset_path: Path,
    golden_rag_cases: list[dict[str, Any]],
    aegis_config: AegisConfig,
) -> None:
    trace_path = Path("artifacts/langsmith_traces.json")
    if trace_path.exists():
        trace_path.unlink()

    def target_fn(inputs: dict[str, Any]) -> dict[str, Any]:
        resp = rag_engine.chat(
            ChatRequest(
                query=str(inputs["question"]),
                mode="normal",
                session_id="langsmith-local-eval",
            )
        )
        return {
            "answer": resp.answer,
            "contexts": [chunk.content for chunk in resp.contexts],
            "citations": resp.citations,
            "guardrail_triggered": resp.guardrail_triggered,
            "trace_id": resp.trace_id,
        }

    evaluator = LangSmithEvaluator(
        mode=aegis_config.llm.mode,
        project_name=aegis_config.llm.langsmith_project,
    )
    report = evaluator.run_experiment(
        dataset_path=golden_dataset_path,
        target_fn=target_fn,
        evaluators=[
            _make_groundedness_evaluator(aegis_config.llm.groundedness_threshold),
            _keyword_recall_evaluator,
            _citation_match_evaluator,
        ],
        experiment_name="aegis-rag-eval",
        trace_output_path=trace_path,
    )

    expected_mode = (
        "live"
        if (
            aegis_config.llm.mode.strip().lower() == "live"
            and os.environ.get("LANGSMITH_API_KEY", "").strip()
        )
        else "local"
    )
    assert report.mode == expected_mode
    assert report.experiment_name == "aegis-rag-eval"
    assert report.dataset_size == len(golden_rag_cases)
    assert len(report.runs) == len(golden_rag_cases)
    assert report.mean_scores["groundedness"] >= aegis_config.llm.groundedness_threshold
    assert report.mean_scores["keyword_recall"] >= 0.90
    assert report.mean_scores["citation_match"] == 1.0

    assert trace_path.is_file()
    persisted = ExperimentReport.model_validate_json(trace_path.read_text(encoding="utf-8"))
    assert persisted.experiment_name == "aegis-rag-eval"
    assert persisted.dataset_size == len(golden_rag_cases)
    assert persisted.mean_scores == report.mean_scores
    assert all(run.error is None for run in persisted.runs)


def test_langsmith_sdk_evaluate_executes_real_examples_without_upload(
    tmp_path: Path,
    rag_engine: RagEngine,
    golden_dataset_path: Path,
    golden_rag_cases: list[dict[str, Any]],
    aegis_config: AegisConfig,
) -> None:
    def target_fn(inputs: dict[str, Any]) -> dict[str, Any]:
        resp = rag_engine.chat(
            ChatRequest(
                query=str(inputs["question"]),
                mode="normal",
                session_id="langsmith-sdk-eval",
            )
        )
        return {
            "answer": resp.answer,
            "contexts": [chunk.content for chunk in resp.contexts],
            "citations": resp.citations,
        }

    trace_path = tmp_path / "sdk_traces.json"
    evaluator = LangSmithEvaluator(
        mode="live",
        project_name=aegis_config.llm.langsmith_project,
        upload_runs=False,
    )
    report = evaluator.run_experiment(
        dataset_path=golden_dataset_path,
        target_fn=target_fn,
        evaluators=[
            _make_groundedness_evaluator(aegis_config.llm.groundedness_threshold),
            _keyword_recall_evaluator,
            _citation_match_evaluator,
        ],
        experiment_name="aegis-sdk-smoke",
        trace_output_path=trace_path,
    )

    assert report.mode == "live"
    assert report.dataset_size == len(golden_rag_cases)
    assert len(report.runs) == len(golden_rag_cases)
    assert report.mean_scores["groundedness"] >= aegis_config.llm.groundedness_threshold
    assert report.mean_scores["citation_match"] == 1.0
    assert trace_path.is_file()


def test_langsmith_evaluator_uploads_dataset_in_live_mode(
    tmp_path: Path,
    golden_dataset_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    aegis_config: AegisConfig,
) -> None:
    import uuid

    import langsmith
    import langsmith.evaluation

    monkeypatch.setenv("LANGSMITH_API_KEY", "ls-test-key")
    recorded: dict[str, Any] = {}
    dataset_uuid = uuid.uuid4()

    class FakeClient:
        def create_dataset(self, *, dataset_name: str, description: str = "") -> SimpleNamespace:
            recorded["dataset_name"] = dataset_name
            recorded["description"] = description
            return SimpleNamespace(id=dataset_uuid, name=dataset_name)

        def create_examples(
            self, *, dataset_id: Any, examples: list[dict[str, Any]]
        ) -> dict[str, Any]:
            recorded["dataset_id"] = dataset_id
            recorded["examples_count"] = len(examples)
            return {"count": len(examples)}

    def fake_evaluate(target_fn: Any, **kwargs: Any) -> list[dict[str, Any]]:
        recorded["target_fn"] = target_fn
        recorded["experiment_prefix"] = kwargs.get("experiment_prefix")
        recorded["data_arg"] = kwargs.get("data")
        return [
            {
                "run": SimpleNamespace(
                    id="ls-live-run-1",
                    inputs={"id": "rag-sec-01", "question": "When is MFA required?"},
                    outputs={
                        "answer": "MFA is required within 24 hours.",
                        "contexts": ["24 hours"],
                    },
                ),
                "example": SimpleNamespace(
                    inputs={"id": "rag-sec-01", "question": "When is MFA required?"},
                    outputs={"ground_truth": "MFA is required within 24 hours."},
                ),
                "evaluation_results": {
                    "results": [SimpleNamespace(key="groundedness", score=1.0, comment="ok")]
                },
            }
        ]

    monkeypatch.setattr(langsmith, "Client", FakeClient)
    monkeypatch.setattr(langsmith.evaluation, "evaluate", fake_evaluate)

    trace_path = tmp_path / "live_traces.json"
    evaluator = LangSmithEvaluator(
        mode="live",
        project_name=aegis_config.llm.langsmith_project,
        upload_runs=True,
    )
    report = evaluator.run_experiment(
        dataset_path=golden_dataset_path,
        target_fn=lambda inp: {"answer": inp["question"]},
        evaluators=[_make_groundedness_evaluator(aegis_config.llm.groundedness_threshold)],
        experiment_name="aegis-live-smoke",
        trace_output_path=trace_path,
    )

    assert recorded["experiment_prefix"] == "aegis-live-smoke"
    assert recorded["dataset_id"] == dataset_uuid
    assert recorded["examples_count"] == 8
    assert recorded["data_arg"] == recorded["dataset_name"]
    assert report.mode == "live"
    assert report.mean_scores["groundedness"] == 1.0
    assert trace_path.is_file()
