"""Selenium WebDriver Page Object adapter for dual-engine web parity verification."""

from __future__ import annotations

import asyncio
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from playwright.sync_api import sync_playwright
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.webdriver import WebDriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait


def _query_playwright_chromium() -> str | None:
    """Return Playwright's managed Chromium executable path if installed."""
    try:
        with sync_playwright() as playwright:
            exe_path = playwright.chromium.executable_path
        return exe_path if exe_path and Path(exe_path).is_file() else None
    except Exception:
        return None


def resolve_chromium_binary() -> str | None:
    """Resolve a local Chromium/Chrome binary without conflicting with active asyncio loops."""
    for env_key in ("AEGIS_CHROME_BIN", "CHROME_BIN"):
        override = os.environ.get(env_key, "").strip()
        if override and Path(override).is_file():
            return override

    try:
        asyncio.get_running_loop()
        in_running_loop = True
    except RuntimeError:
        in_running_loop = False

    if in_running_loop:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=1) as executor:
            pw_binary = executor.submit(_query_playwright_chromium).result()
    else:
        pw_binary = _query_playwright_chromium()

    if pw_binary:
        return pw_binary

    for candidate in ("google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(candidate)
        if found:
            return found

    return None


def build_chrome_options(
    *,
    headless: bool = True,
    binary_location: str | None = None,
) -> Options:
    """Build deterministic headless ChromeOptions compatible with CI and local Chromium."""
    options = Options()
    resolved_binary = binary_location or resolve_chromium_binary()
    if resolved_binary:
        options.binary_location = resolved_binary

    if headless:
        options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--window-size=1280,800")
    options.add_argument("--proxy-bypass-list=<-loopback>")
    return options


@contextmanager
def _localhost_no_proxy() -> Iterator[None]:
    """Ensure localhost/127.0.0.1 bypasses ambient HTTP_PROXY during WebDriver init."""
    saved: dict[str, str | None] = {key: os.environ.get(key) for key in ("NO_PROXY", "no_proxy")}
    required = ("localhost", "127.0.0.1")
    try:
        for key in ("NO_PROXY", "no_proxy"):
            existing = [entry.strip() for entry in (saved[key] or "").split(",") if entry.strip()]
            for host in required:
                if host not in existing:
                    existing.append(host)
            os.environ[key] = ",".join(existing)
        yield
    finally:
        for key, prev_value in saved.items():
            if prev_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev_value


class SeleniumPortalPage:
    """Selenium WebDriver Page Object mirroring PortalHomePage and ChatAssistantPage."""

    def __init__(
        self,
        base_url: str,
        *,
        driver: WebDriver | None = None,
        headless: bool = True,
        binary_location: str | None = None,
        timeout_s: float = 15.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._closed = False

        if driver is not None:
            self.driver = driver
            self._owns_driver = False
        else:
            options = build_chrome_options(headless=headless, binary_location=binary_location)
            with _localhost_no_proxy():
                self.driver = webdriver.Chrome(options=options)
            self._owns_driver = True

    def __enter__(self) -> SeleniumPortalPage:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _wait(self) -> WebDriverWait[WebDriver]:
        return WebDriverWait(self.driver, self.timeout_s)

    @staticmethod
    def _testid(value: str) -> tuple[str, str]:
        return (By.CSS_SELECTOR, f"[data-testid='{value}']")

    def open(self) -> SeleniumPortalPage:
        """Navigate to the portal home page `/` and wait until the hero heading renders."""
        self.driver.get(f"{self.base_url}/")
        self._wait().until(EC.visibility_of_element_located(self._testid("hero-title")))
        return self

    def get_hero_title(self) -> str:
        """Return the main hero heading text."""
        element = self._wait().until(EC.visibility_of_element_located(self._testid("hero-title")))
        return element.text.strip()

    def get_docs_count(self) -> str:
        """Return the displayed indexed corpus document count."""
        element = self._wait().until(EC.visibility_of_element_located(self._testid("docs-count")))
        return element.text.strip()

    def open_chat(self) -> SeleniumPortalPage:
        """Click the navigation link to open `/chat` and wait until chat input is ready."""
        link = self._wait().until(EC.element_to_be_clickable(self._testid("nav-chat-link")))
        link.click()
        self._wait().until(lambda drv: drv.current_url.rstrip("/").endswith("/chat"))
        self._wait().until(EC.visibility_of_element_located(self._testid("chat-input")))
        return self

    def ask(self, prompt: str) -> str:
        """Submit `prompt` to the assistant, wait for completion, and return the answer text."""
        input_el = self._wait().until(EC.visibility_of_element_located(self._testid("chat-input")))
        input_el.clear()
        if prompt:
            input_el.send_keys(prompt)

        send_btn = self._wait().until(EC.element_to_be_clickable(self._testid("chat-send-btn")))
        answer_el = self.driver.find_element(*self._testid("chat-answer"))

        if prompt.strip():
            # Clear prior answer text so repeated identical prompts are deterministically awaited.
            self.driver.execute_script("arguments[0].textContent = ''", answer_el)
            send_btn.click()

            def _response_completed(drv: WebDriver) -> bool:
                btn = drv.find_element(*self._testid("chat-send-btn"))
                ans = drv.find_element(*self._testid("chat-answer")).text.strip()
                banner = drv.find_element(*self._testid("chat-error-banner"))
                return btn.is_enabled() and (banner.is_displayed() or bool(ans))

            self._wait().until(_response_completed)
        else:
            send_btn.click()
            self._wait().until(EC.visibility_of_element_located(self._testid("chat-error-banner")))

        return self.driver.find_element(*self._testid("chat-answer")).text.strip()

    def get_citations(self) -> list[str]:
        """Return parsed source citation IDs rendered below the answer."""
        raw = self.driver.find_element(*self._testid("chat-citations")).text.strip()
        prefix = "Citations:"
        if raw.startswith(prefix):
            raw = raw[len(prefix) :].strip()
        if not raw or raw == "None":
            return []
        return [item.strip() for item in raw.split(",") if item.strip()]

    def get_error_banner(self) -> str | None:
        """Return the visible error banner text, or None if hidden."""
        banner = self.driver.find_element(*self._testid("chat-error-banner"))
        if not banner.is_displayed():
            return None
        return banner.text.strip()

    def is_guardrail_triggered(self) -> bool:
        """Return True when the guardrail status badge reports a triggered guardrail."""
        badge_text = self.driver.find_element(*self._testid("guardrail-badge")).text.strip()
        return "Triggered" in badge_text

    def close(self) -> None:
        """Quit the owned Selenium WebDriver session idempotently."""
        if not self._closed and self._owns_driver:
            self.driver.quit()
        self._closed = True
