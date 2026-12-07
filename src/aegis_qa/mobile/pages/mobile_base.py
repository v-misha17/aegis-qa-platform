"""Base mobile Page Object with dual-platform locator resolution and explicit waits."""

from __future__ import annotations

from typing import Literal

from appium.webdriver.webdriver import WebDriver
from appium.webdriver.webelement import WebElement
from selenium.common.exceptions import NoSuchElementException, StaleElementReferenceException
from selenium.webdriver.support.ui import WebDriverWait

from aegis_qa.engine.retry import WaitEngine

PlatformSlug = Literal["android", "ios"]
LocatorMap = dict[PlatformSlug, tuple[str, str]]


class MobileBasePage:
    """Shared base class for cross-platform Android and iOS screen objects."""

    def __init__(
        self,
        driver: WebDriver,
        platform: PlatformSlug,
        timeout_s: float = 10.0,
    ) -> None:
        if platform not in ("android", "ios"):
            raise ValueError(f"Unsupported mobile platform: {platform!r}")
        self.driver = driver
        self.platform: PlatformSlug = platform
        self.timeout_s = timeout_s
        self.wait_engine = WaitEngine()

    def resolve_locator(self, locators: LocatorMap) -> tuple[str, str]:
        """Return the `(by, value)` locator tuple for the active platform."""
        if self.platform not in locators:
            raise KeyError(f"Missing locator for platform {self.platform!r} in {locators!r}")
        return locators[self.platform]

    def find(self, locators: LocatorMap, timeout_s: float | None = None) -> WebElement:
        """Wait explicitly for an element to be located in the current view."""
        by, value = self.resolve_locator(locators)
        wait = WebDriverWait(
            self.driver,
            timeout_s if timeout_s is not None else self.timeout_s,
            poll_frequency=0.05,
            ignored_exceptions=(NoSuchElementException, StaleElementReferenceException),
        )
        return wait.until(lambda d: d.find_element(by, value))

    def tap(self, locators: LocatorMap) -> None:
        """Wait for an element and tap/click it."""
        element = self.find(locators)
        element.click()

    def type_text(self, locators: LocatorMap, text: str, clear_first: bool = True) -> None:
        """Locate an input element, optionally clear it, and enter `text`."""
        element = self.find(locators)
        if clear_first:
            element.clear()
        element.send_keys(text)

    def get_text(self, locators: LocatorMap) -> str:
        """Return the visible text of the located element."""
        return self.find(locators).text

    def is_displayed(self, locators: LocatorMap) -> bool:
        """Return True if the element exists and is currently displayed."""
        by, value = self.resolve_locator(locators)
        try:
            return bool(self.driver.find_element(by, value).is_displayed())
        except (NoSuchElementException, StaleElementReferenceException):
            return False

    def wait_for_non_empty_text(self, locators: LocatorMap, timeout_s: float | None = None) -> str:
        """Poll with `WaitEngine` until the target element exposes non-empty text."""
        effective_timeout = timeout_s if timeout_s is not None else self.timeout_s

        def _read_non_empty() -> str | None:
            text = self.get_text(locators).strip()
            return text if text else None

        return self.wait_engine.until(
            _read_non_empty,
            timeout_s=effective_timeout,
            poll_s=0.05,
            message=f"Timed out waiting for non-empty text on {self.resolve_locator(locators)!r}",
        )

    def capture_screenshot(self) -> str:
        """Capture and return a base64-encoded PNG screenshot from the active session."""
        return self.driver.get_screenshot_as_base64()
