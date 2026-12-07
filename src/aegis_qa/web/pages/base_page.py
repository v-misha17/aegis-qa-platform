"""Base Playwright Page Object with navigation, readiness checks, and axe-core audits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from playwright.sync_api import Page

_AXE_SCRIPT_PATH = Path(__file__).resolve().parents[4] / "node_modules/axe-core/axe.min.js"


class BasePage:
    """Base Page Object Model wrapping a Playwright Page and base URL."""

    def __init__(self, page: Page, base_url: str) -> None:
        self.page = page
        self.base_url = base_url.rstrip("/")

    def goto(self, path: str = "/") -> None:
        """Navigate to `path` relative to `base_url` and wait until ready."""
        normalized = path if path.startswith("/") else f"/{path}"
        self.page.goto(f"{self.base_url}{normalized}", wait_until="domcontentloaded")
        self.wait_for_ready()

    def wait_for_ready(self) -> None:
        """Wait for DOM load completion and network quiescence."""
        self.page.wait_for_load_state("domcontentloaded")
        self.page.wait_for_load_state("networkidle")

    def inject_axe_and_audit(self) -> list[dict[str, Any]]:
        """Inject local axe-core and return accessibility violations for the current page."""
        if not _AXE_SCRIPT_PATH.is_file():
            raise FileNotFoundError(
                f"axe-core bundle not found at {_AXE_SCRIPT_PATH}. Run `npm install` first."
            )
        self.page.add_script_tag(path=str(_AXE_SCRIPT_PATH))
        violations: list[dict[str, Any]] = self.page.evaluate(
            "async () => (await axe.run()).violations"
        )
        return violations
