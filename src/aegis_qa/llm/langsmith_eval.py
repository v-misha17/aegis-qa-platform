"""Dual-mode LangSmith / LocalTraceStore experiment runner and trace persistence."""

from __future__ import annotations

import inspect
import json
import os
import time
import uuid
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class TraceRunRecord(BaseModel):
    """Single evaluated example run with inputs, outputs, scores, and latency."""

    run_id: str
    example_id: str
    inputs: dict[str, Any]
    outputs: dict[str, Any]
    reference_outputs: dict[str, Any] = Field(default_factory=dict)
    scores: dict[str, float] = Field(default_factory=dict)
    comments: dict[str, str] = Field(default_factory=dict)
    latency_ms: float = 0.0
    error: str | None = None


class ExperimentReport(BaseModel):
    """Aggregate report for a LangSmith or local trace evaluation experiment."""

    experiment_name: str
    mode: Literal["local", "live"]
    dataset_size: int
    mean_scores: dict[str, float]
    runs: list[TraceRunRecord]
    trace_file: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class LocalTraceStore:
    """In-memory and JSON-backed local trace store mirroring LangSmith experiment output."""

    def __init__(self) -> None:
        self._runs: list[TraceRunRecord] = []

    def clear(self) -> None:
        """Reset stored trace runs."""
        self._runs.clear()

    def record_run(self, record: TraceRunRecord) -> None:
        """Append a TraceRunRecord to the store."""
        self._runs.append(record)

    def list_runs(self) -> list[TraceRunRecord]:
        """Return a shallow copy of recorded runs."""
        return list(self._runs)

    @staticmethod
    def write_report(report: ExperimentReport, output_path: Path) -> Path:
        """Persist an ExperimentReport as formatted JSON to `output_path`."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return output_path


def _load_jsonl_dataset(dataset_path: Path) -> list[dict[str, Any]]:
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found: {dataset_path}")
    rows: list[dict[str, Any]] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            rows.append(json.loads(stripped))
    return rows


def _split_example(
    row: dict[str, Any],
    index: int,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    example_id = str(row.get("id") or f"example-{index}")
    reference_keys = {
        "ground_truth",
        "expected_contexts",
        "expected_doc_ids",
        "expected_keywords",
        "reference",
    }
    inputs = {k: v for k, v in row.items() if k not in reference_keys}
    if "question" not in inputs and "query" in inputs:
        inputs["question"] = inputs["query"]
    reference_outputs = {k: v for k, v in row.items() if k in reference_keys}
    return example_id, inputs, reference_outputs


def _invoke_evaluator(
    evaluator: Callable[..., Any],
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> tuple[dict[str, float], dict[str, str]]:
    sig = inspect.signature(evaluator)
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == p.VAR_POSITIONAL for p in sig.parameters.values())

    if has_varargs or len(positional) >= 3:
        raw = evaluator(inputs, outputs, reference_outputs)
    elif len(positional) == 2:
        raw = evaluator(inputs, outputs)
    else:
        raw = evaluator(outputs)

    scores: dict[str, float] = {}
    comments: dict[str, str] = {}

    if isinstance(raw, dict):
        if "key" in raw and "score" in raw:
            key = str(raw["key"])
            scores[key] = float(raw["score"])
            if raw.get("comment"):
                comments[key] = str(raw["comment"])
        else:
            for key, val in raw.items():
                if isinstance(val, (int, float, bool)):
                    scores[str(key)] = float(val)
    elif isinstance(raw, (int, float, bool)):
        key = getattr(evaluator, "__name__", "score")
        scores[key] = float(raw)

    return scores, comments


def _compute_mean_scores(runs: list[TraceRunRecord]) -> dict[str, float]:
    buckets: dict[str, list[float]] = defaultdict(list)
    for run in runs:
        for key, score in run.scores.items():
            buckets[key].append(float(score))
    return {
        key: round(sum(vals) / len(vals), 4)
        for key, vals in sorted(buckets.items())
        if vals
    }


class LangSmithEvaluator:
    """Dual-mode evaluator delegating to LangSmith live or LocalTraceStore offline."""

    def __init__(
        self,
        mode: str = "local",
        project_name: str = "aegis-qa-platform",
        upload_runs: bool = True,
    ) -> None:
        self.mode = mode.strip().lower()
        self.project_name = project_name
        self.upload_runs = upload_runs
        self.trace_store = LocalTraceStore()

    def _is_live_enabled(self) -> bool:
        if self.mode != "live":
            return False
        if not self.upload_runs:
            return True
        return bool(os.environ.get("LANGSMITH_API_KEY", "").strip())

    def run_experiment(
        self,
        dataset_path: Path,
        target_fn: Callable[[dict[str, Any]], dict[str, Any]],
        evaluators: list[Callable[..., Any]],
        experiment_name: str = "aegis-rag-eval",
        trace_output_path: Path = Path("artifacts/langsmith_traces.json"),
    ) -> ExperimentReport:
        """Run an evaluation experiment and persist trace runs + aggregate scores."""
        rows = _load_jsonl_dataset(dataset_path)
        self.trace_store.clear()

        if self._is_live_enabled():
            return self._run_live(
                rows=rows,
                target_fn=target_fn,
                evaluators=evaluators,
                experiment_name=experiment_name,
                trace_output_path=trace_output_path,
            )

        return self._run_local(
            rows=rows,
            target_fn=target_fn,
            evaluators=evaluators,
            experiment_name=experiment_name,
            trace_output_path=trace_output_path,
        )

    def _run_local(
        self,
        *,
        rows: list[dict[str, Any]],
        target_fn: Callable[[dict[str, Any]], dict[str, Any]],
        evaluators: list[Callable[..., Any]],
        experiment_name: str,
        trace_output_path: Path,
    ) -> ExperimentReport:
        for idx, row in enumerate(rows):
            example_id, inputs, reference_outputs = _split_example(row, idx)
            run_id = f"ls-local-{uuid.uuid4().hex[:12]}"
            start = time.perf_counter()
            outputs: dict[str, Any] = {}
            error_msg: str | None = None
            scores: dict[str, float] = {}
            comments: dict[str, str] = {}

            try:
                outputs = target_fn(inputs)
                for evaluator in evaluators:
                    ev_scores, ev_comments = _invoke_evaluator(
                        evaluator,
                        inputs,
                        outputs,
                        reference_outputs,
                    )
                    scores.update(ev_scores)
                    comments.update(ev_comments)
            except Exception as exc:  # noqa: BLE001
                error_msg = str(exc)

            latency_ms = round((time.perf_counter() - start) * 1000, 3)
            self.trace_store.record_run(
                TraceRunRecord(
                    run_id=run_id,
                    example_id=example_id,
                    inputs=inputs,
                    outputs=outputs,
                    reference_outputs=reference_outputs,
                    scores=scores,
                    comments=comments,
                    latency_ms=latency_ms,
                    error=error_msg,
                )
            )

        runs = self.trace_store.list_runs()
        report = ExperimentReport(
            experiment_name=experiment_name,
            mode="local",
            dataset_size=len(rows),
            mean_scores=_compute_mean_scores(runs),
            runs=runs,
            trace_file=str(trace_output_path),
        )
        self.trace_store.write_report(report, trace_output_path)
        return report

    def _run_live(
        self,
        *,
        rows: list[dict[str, Any]],
        target_fn: Callable[[dict[str, Any]], dict[str, Any]],
        evaluators: list[Callable[..., Any]],
        experiment_name: str,
        trace_output_path: Path,
    ) -> ExperimentReport:
        from langsmith import Client, schemas
        from langsmith.evaluation import evaluate as ls_evaluate

        def _wrap_evaluator(evaluator: Callable[..., Any]) -> Callable[..., Any]:
            sig = inspect.signature(evaluator)
            if len(sig.parameters) == 2 and "run" in sig.parameters:
                return evaluator

            def _sdk_evaluator(run: Any, example: Any) -> Any:
                inputs = getattr(example, "inputs", {}) or {}
                outputs = getattr(run, "outputs", {}) or {}
                reference_outputs = getattr(example, "outputs", {}) or {}
                return evaluator(inputs, outputs, reference_outputs)

            _sdk_evaluator.__name__ = getattr(evaluator, "__name__", "aegis_evaluator")
            return _sdk_evaluator

        sdk_evaluators = [_wrap_evaluator(ev) for ev in evaluators]
        now = datetime.now(UTC)
        dataset_id = uuid.uuid4()
        examples: list[schemas.Example] = []
        raw_examples: list[dict[str, Any]] = []

        for idx, row in enumerate(rows):
            example_id, inputs, reference_outputs = _split_example(row, idx)
            meta = {"example_id": example_id}
            raw_examples.append(
                {
                    "inputs": inputs,
                    "outputs": reference_outputs,
                    "metadata": meta,
                }
            )
            examples.append(
                schemas.Example(
                    id=uuid.uuid4(),
                    dataset_id=dataset_id,
                    inputs=inputs,
                    outputs=reference_outputs,
                    metadata=meta,
                    created_at=now,
                    modified_at=now,
                )
            )

        if self.upload_runs:
            client = Client()
            dataset_name = f"{experiment_name}-{uuid.uuid4().hex[:8]}"
            dataset = client.create_dataset(
                dataset_name=dataset_name,
                description=f"Aegis QA automated eval dataset for {experiment_name}",
            )
            client.create_examples(dataset_id=dataset.id, examples=raw_examples)
            results = ls_evaluate(
                target_fn,
                data=dataset.name,
                evaluators=sdk_evaluators,
                experiment_prefix=experiment_name,
                client=client,
                metadata={"project": self.project_name},
            )
        else:
            results = ls_evaluate(
                target_fn,
                data=examples,
                evaluators=sdk_evaluators,
                experiment_prefix=experiment_name,
                upload_runs=False,
                metadata={"project": self.project_name},
            )

        for idx, item in enumerate(results):
            run = item.get("run")
            example = item.get("example")
            eval_results = item.get("evaluation_results", {}).get("results", [])
            scores: dict[str, float] = {}
            comments: dict[str, str] = {}
            for ev in eval_results:
                if getattr(ev, "score", None) is not None:
                    scores[str(ev.key)] = float(ev.score)
                if getattr(ev, "comment", None):
                    comments[str(ev.key)] = str(ev.comment)

            example_inputs = getattr(example, "inputs", None) if example is not None else None
            run_inputs = example_inputs or (getattr(run, "inputs", {}) or {})
            run_outputs = getattr(run, "outputs", {}) or {}
            ref_outputs = getattr(example, "outputs", {}) if example is not None else {}
            example_id = str(run_inputs.get("id") or f"example-{idx}")
            self.trace_store.record_run(
                TraceRunRecord(
                    run_id=str(getattr(run, "id", uuid.uuid4())),
                    example_id=example_id,
                    inputs=run_inputs,
                    outputs=run_outputs,
                    reference_outputs=ref_outputs or {},
                    scores=scores,
                    comments=comments,
                )
            )

        runs = self.trace_store.list_runs()
        report = ExperimentReport(
            experiment_name=experiment_name,
            mode="live",
            dataset_size=len(rows),
            mean_scores=_compute_mean_scores(runs),
            runs=runs,
            trace_file=str(trace_output_path),
        )
        self.trace_store.write_report(report, trace_output_path)
        return report
