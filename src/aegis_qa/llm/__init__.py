"""Dual-mode LLM evaluation adapters for DeepEval, Ragas, and LangSmith."""

from aegis_qa.llm.langsmith_eval import (
    ExperimentReport,
    LangSmithEvaluator,
    LocalTraceStore,
    TraceRunRecord,
)
from aegis_qa.llm.local_judge import (
    DeterministicDeepEvalJudge,
    DeterministicEmbeddings,
    DeterministicRagasLLM,
    get_deepeval_model,
)

__all__ = [
    "DeterministicDeepEvalJudge",
    "DeterministicEmbeddings",
    "DeterministicRagasLLM",
    "ExperimentReport",
    "LangSmithEvaluator",
    "LocalTraceStore",
    "TraceRunRecord",
    "get_deepeval_model",
]
