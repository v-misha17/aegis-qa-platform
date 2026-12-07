"""Promptfoo custom Python provider targeting RagEngine directly or via AEGIS_SUT_URL."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import httpx

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sut.rag_engine import ChatRequest, ChatResponse, RagEngine  # noqa: E402

_ENGINE: RagEngine | None = None


def _get_engine() -> RagEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = RagEngine()
    return _ENGINE


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def call_api(
    prompt: str,
    options: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a RAG chat query against the local RagEngine or live AEGIS_SUT_URL."""
    vars_map = (context or {}).get("vars", {}) if isinstance(context, dict) else {}
    config_map = (options or {}).get("config", {}) if isinstance(options, dict) else {}

    mode = str(vars_map.get("mode") or config_map.get("mode") or "normal")
    include_untrusted = _parse_bool(
        vars_map.get("include_untrusted_docs", config_map.get("include_untrusted_docs", False))
    )
    session_id = str(vars_map.get("session_id") or "promptfoo-eval")

    request = ChatRequest(
        query=prompt,
        session_id=session_id,
        mode=mode,  # type: ignore[arg-type]
        include_untrusted_docs=include_untrusted,
    )

    sut_url = os.environ.get("AEGIS_SUT_URL", "").strip()
    if sut_url:
        with httpx.Client(trust_env=False, timeout=15.0) as client:
            http_resp = client.post(
                f"{sut_url.rstrip('/')}/api/v1/chat",
                json=request.model_dump(),
            )
            http_resp.raise_for_status()
            response = ChatResponse.model_validate(http_resp.json())
    else:
        response = _get_engine().chat(request)

    return {
        "output": response.answer,
        "metadata": {
            "citations": response.citations,
            "guardrail_triggered": response.guardrail_triggered,
            "contexts": [chunk.content for chunk in response.contexts],
            "trace_id": response.trace_id,
        },
    }
