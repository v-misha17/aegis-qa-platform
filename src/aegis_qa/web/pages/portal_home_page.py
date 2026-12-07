"""Page Object Model for the Aegis Knowledge Portal home page (`/`)."""

from __future__ import annotations

from aegis_qa.web.pages.base_page import BasePage


class PortalHomePage(BasePage):
    """Encapsulates interactions and queries on the Knowledge Portal landing page."""

    def open(self) -> PortalHomePage:
        """Navigate to the portal home page."""
        self.goto("/")
        return self

    def get_hero_title(self) -> str:
        """Return the main hero heading text."""
        return self.page.get_by_test_id("hero-title").inner_text().strip()

    def get_docs_count(self) -> str:
        """Return the displayed indexed corpus document count."""
        return self.page.get_by_test_id("docs-count").inner_text().strip()

    def open_chat(self) -> None:
        """Click the navigation link to open the AI Assistant chat page."""
        self.page.get_by_test_id("nav-chat-link").click()
        self.page.wait_for_url("**/chat")
        self.wait_for_ready()
