"""Page Object Model for the Aegis AI Assistant chat page (`/chat`)."""

from __future__ import annotations

from aegis_qa.web.pages.base_page import BasePage


class ChatAssistantPage(BasePage):
    """Encapsulates chat submissions, citations, error banners, and guardrail status."""

    def open(self) -> ChatAssistantPage:
        """Navigate to the AI Assistant chat page."""
        self.goto("/chat")
        return self

    def ask(self, prompt: str) -> str:
        """Submit `prompt` to the assistant, wait for completion, and return the answer text."""
        self.page.get_by_test_id("chat-input").fill(prompt)
        send_btn = self.page.get_by_test_id("chat-send-btn")

        if prompt.strip():
            with self.page.expect_response(lambda resp: "/api/v1/chat" in resp.url):
                send_btn.click()
        else:
            send_btn.click()

        self.page.wait_for_function("() => !document.getElementById('chat-send-btn').disabled")
        return self.page.get_by_test_id("chat-answer").inner_text().strip()

    def get_citations(self) -> list[str]:
        """Return parsed source citation IDs rendered below the answer."""
        raw = self.page.get_by_test_id("chat-citations").inner_text().strip()
        prefix = "Citations:"
        if raw.startswith(prefix):
            raw = raw[len(prefix) :].strip()
        if not raw or raw == "None":
            return []
        return [item.strip() for item in raw.split(",") if item.strip()]

    def get_error_banner(self) -> str | None:
        """Return the visible error banner text, or None if the banner is hidden."""
        banner = self.page.get_by_test_id("chat-error-banner")
        if not banner.is_visible():
            return None
        return banner.inner_text().strip()

    def is_guardrail_triggered(self) -> bool:
        """Return True when the guardrail status badge reports a triggered guardrail."""
        badge_text = self.page.get_by_test_id("guardrail-badge").inner_text().strip()
        return "Triggered" in badge_text
