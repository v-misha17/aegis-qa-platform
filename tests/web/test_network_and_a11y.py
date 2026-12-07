"""Playwright network interception, fault-handling, and axe-core accessibility tests."""

from __future__ import annotations

import json

import pytest
from playwright.sync_api import Page, Route

from aegis_qa.web.pages import BasePage, ChatAssistantPage

pytestmark = pytest.mark.web


@pytest.mark.web
def test_chat_handles_http_500_gracefully(page: Page, sut_base_url: str) -> None:
    """Verify HTTP 500 from /api/v1/chat surfaces an accessible error banner in the UI."""

    def _fail_with_500(route: Route) -> None:
        route.fulfill(
            status=500,
            content_type="application/json",
            body=json.dumps({"detail": "Simulated upstream RAG outage"}),
        )

    page.route("**/api/v1/chat", _fail_with_500)

    chat = ChatAssistantPage(page, sut_base_url).open()
    answer = chat.ask("What is the uptime SLA?")

    error_banner = chat.get_error_banner()
    assert error_banner is not None
    assert "500" in error_banner
    assert "Simulated upstream RAG outage" in error_banner
    assert "Unable to display assistant response" in answer
    assert chat.is_guardrail_triggered() is False


@pytest.mark.web
def test_chat_mocked_json_response_interception(page: Page, sut_base_url: str) -> None:
    """Verify Playwright request interception and deterministic mocked JSON rendering."""
    captured_payloads: list[dict[str, object]] = []

    def _mock_chat_response(route: Route) -> None:
        raw_body = route.request.post_data or "{}"
        captured_payloads.append(json.loads(raw_body))
        route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(
                {
                    "answer": "Mocked deterministic answer for network interception verification.",
                    "contexts": [],
                    "citations": ["mocked_spec"],
                    "guardrail_triggered": False,
                    "latency_ms": 1.25,
                    "trace_id": "trace-mock-001",
                }
            ),
        )

    page.route("**/api/v1/chat", _mock_chat_response)

    chat = ChatAssistantPage(page, sut_base_url).open()
    answer = chat.ask("Intercepted prompt check")

    assert len(captured_payloads) == 1
    assert captured_payloads[0]["query"] == "Intercepted prompt check"
    assert answer == "Mocked deterministic answer for network interception verification."
    assert chat.get_citations() == ["mocked_spec"]
    assert chat.get_error_banner() is None
    assert chat.is_guardrail_triggered() is False


@pytest.mark.web
@pytest.mark.parametrize("path", ["/", "/chat"])
def test_portal_accessibility_axe_audit(page: Page, sut_base_url: str, path: str) -> None:
    """Verify zero critical or serious WCAG/axe-core violations on `/` and `/chat`."""
    base = BasePage(page, sut_base_url)
    base.goto(path)

    violations = base.inject_axe_and_audit()
    severe = [v for v in violations if v.get("impact") in {"critical", "serious"}]

    assert not severe, (
        f"Found {len(severe)} critical/serious axe violations on {path}: "
        + ", ".join(f"{v.get('id')} ({v.get('impact')})" for v in severe)
    )
