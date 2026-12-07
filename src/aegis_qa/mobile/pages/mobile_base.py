"""Base mobile Page Object with dual-platform locator resolution and explicit waits."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

from appium.webdriver.webdriver import WebDriver
from appium.webdriver.webelement import WebElement
from selenium.common.exceptions import NoSuchElementException, StaleElementReferenceException
from selenium.webdriver.common.action_chains import ActionChains
from selenium.webdriver.common.actions import interaction
from selenium.webdriver.common.actions.pointer_input import PointerInput
from selenium.webdriver.support.ui import WebDriverWait

from aegis_qa.engine.retry import WaitEngine
from aegis_qa.mobile.driver_factory import PlatformSlug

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

    @contextmanager
    def _temporary_implicit_wait(self, seconds: float = 0.0) -> Iterator[None]:
        """Temporarily override driver implicit wait for fast state probes."""
        prev_implicit: float | None = None
        try:
            prev_implicit = float(self.driver.timeouts.implicit_wait)
        except Exception:
            prev_implicit = None

        changed = prev_implicit is not None and abs(prev_implicit - seconds) > 1e-6
        if changed:
            self.driver.implicitly_wait(seconds)
        try:
            yield
        finally:
            if changed and prev_implicit is not None:
                self.driver.implicitly_wait(prev_implicit)

    def is_displayed(self, locators: LocatorMap) -> bool:
        """Return True if the element exists and is currently displayed."""
        by, value = self.resolve_locator(locators)
        with self._temporary_implicit_wait(0.0):
            try:
                return bool(self.driver.find_element(by, value).is_displayed())
            except (NoSuchElementException, StaleElementReferenceException):
                return False

    def get_attribute(self, locators: LocatorMap, name: str) -> str | None:
        """Wait for an element and return the value of attribute `name`."""
        return self.find(locators).get_attribute(name)

    def wait_until_invisible(self, locators: LocatorMap, timeout_s: float = 5.0) -> bool:
        """Poll until the element is absent or not displayed; return False on timeout."""
        with self._temporary_implicit_wait(0.0):
            try:
                return bool(
                    self.wait_engine.until(
                        lambda: not self.is_displayed(locators),
                        timeout_s=timeout_s,
                        poll_s=0.05,
                        message=(
                            "Timed out waiting for element to become invisible: "
                            f"{self.resolve_locator(locators)!r}"
                        ),
                    )
                )
            except TimeoutError:
                return False

    def swipe_up(self, duration_ms: int = 300) -> None:
        """Perform a vertical touch swipe-up gesture via W3C ActionChains."""
        if duration_ms < 0:
            raise ValueError("duration_ms must be non-negative.")
        rect = self.driver.get_window_rect()
        width = int(rect["width"])
        height = int(rect["height"])
        center_x = width // 2
        start_y = int(height * 0.8)
        end_y = int(height * 0.2)

        finger = PointerInput(interaction.POINTER_TOUCH, "finger")
        actions = ActionChains(self.driver, duration=duration_ms, devices=[finger])
        finger.create_pointer_move(origin="viewport", duration=0, x=center_x, y=start_y)
        actions.w3c_actions.pointer_action.pointer_down()
        actions.w3c_actions.pointer_action.move_to_location(center_x, end_y)
        actions.w3c_actions.pointer_action.pointer_up()
        actions.perform()

    def get_orientation(self) -> str:
        """Return the active device orientation (`PORTRAIT` or `LANDSCAPE`)."""
        return str(self.driver.orientation).upper()

    def set_orientation(self, orientation: Literal["PORTRAIT", "LANDSCAPE"]) -> None:
        """Set the device orientation to `PORTRAIT` or `LANDSCAPE`."""
        if orientation not in ("PORTRAIT", "LANDSCAPE"):
            raise ValueError(f"Unsupported orientation: {orientation!r}")
        self.driver.orientation = orientation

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
