"""Appium Android & iOS POM tests executed end-to-end against W3CAppiumHarness or live Appium."""

from __future__ import annotations

import base64
import json
import threading
import time
import urllib.request
import xml.etree.ElementTree as ET

import pytest
from appium.options.android import UiAutomator2Options
from appium.options.ios import XCUITestOptions
from appium.webdriver.common.appiumby import AppiumBy
from appium.webdriver.webdriver import WebDriver
from pydantic import ValidationError
from selenium.common.exceptions import NoSuchElementException

from aegis_qa.config import AegisConfig
from aegis_qa.mobile.driver_factory import (
    DriverFactory,
    MobileCapabilities,
    PlatformSlug,
    load_mobile_capabilities,
)
from aegis_qa.mobile.pages import AssistantScreen, LoginScreen
from aegis_qa.mobile.w3c_harness import W3CAppiumHarness
from tests.mobile.conftest import mobile_server_url as mobile_server_url_fixture

pytestmark = pytest.mark.mobile


def _create_configured_driver(
    platform: PlatformSlug,
    server_url: str,
    aegis_config: AegisConfig,
) -> WebDriver:
    """Create a mobile driver wired with `aegis_config.mobile` timeouts."""
    return DriverFactory.create_driver(
        platform,
        server_url=server_url,
        implicit_wait_seconds=aegis_config.mobile.implicit_wait_seconds,
        command_timeout_seconds=aegis_config.mobile.command_timeout_seconds,
    )


@pytest.mark.mobile
@pytest.mark.parametrize("platform", ["android", "ios"])
def test_mobile_login_and_assistant_flow(
    platform: PlatformSlug,
    mobile_server_url: tuple[str, W3CAppiumHarness | None],
    aegis_config: AegisConfig,
) -> None:
    """Verify full W3C Appium session lifecycle, login, RAG query, citations, and screenshot."""
    server_url, harness = mobile_server_url
    driver = _create_configured_driver(platform, server_url, aegis_config)
    try:
        login_page = LoginScreen(driver, platform)
        assert login_page.is_error_displayed() is False
        login_page.login("qa.engineer", "aegis-pass-123")

        assistant_page = AssistantScreen(driver, platform)
        assert "Welcome, qa.engineer" in assistant_page.get_welcome_text()

        answer = assistant_page.ask("What is the MFA security policy?")
        assert "MFA" in answer
        assert "TLS 1.3" in answer

        citations = assistant_page.get_citations()
        assert "security_policy.md" in citations

        screenshot_b64 = assistant_page.capture_screenshot()
        png_bytes = base64.b64decode(screenshot_b64)
        assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    finally:
        driver.quit()

    if harness is not None:
        session_cmds = [
            cmd for cmd in harness.command_log if cmd.method == "POST" and cmd.path == "/session"
        ]
        assert len(session_cmds) == 1
        assert session_cmds[0].body is not None
        always_match = session_cmds[0].body["capabilities"]["alwaysMatch"]

        if platform == "android":
            assert always_match["platformName"] == "Android"
            assert always_match["appium:automationName"] == "UiAutomator2"
            assert always_match["appium:deviceName"] == "Pixel_8_API_34"
            assert always_match["appium:appPackage"] == "com.aegis.assistant"
            expected_using = AppiumBy.ACCESSIBILITY_ID
        else:
            assert always_match["platformName"] == "iOS"
            assert always_match["appium:automationName"] == "XCUITest"
            assert always_match["appium:deviceName"] == "iPhone 16"
            assert always_match["appium:bundleId"] == "com.aegis.assistant"
            expected_using = AppiumBy.IOS_PREDICATE

        element_cmds = [
            cmd
            for cmd in harness.command_log
            if cmd.method == "POST" and cmd.path.endswith("/element")
        ]
        assert len(element_cmds) >= 6
        assert all(
            cmd.body is not None and cmd.body["using"] == expected_using for cmd in element_cmds
        )

        paths = [cmd.path for cmd in harness.command_log]
        assert any(p.endswith("/value") for p in paths)
        assert any(p.endswith("/clear") for p in paths)
        assert any(p.endswith("/click") for p in paths)
        assert any(p.endswith("/text") for p in paths)
        assert any(p.endswith("/screenshot") for p in paths)
        assert any(
            cmd.method == "DELETE" and cmd.path.startswith("/session/") and cmd.status_code == 200
            for cmd in harness.command_log
        )


@pytest.mark.mobile
@pytest.mark.parametrize("platform", ["android", "ios"])
def test_mobile_invalid_login_shows_error_banner(
    platform: PlatformSlug,
    mobile_server_url: tuple[str, W3CAppiumHarness | None],
    aegis_config: AegisConfig,
) -> None:
    """Verify invalid credentials keep user on login screen and display error banner."""
    server_url, _harness = mobile_server_url
    driver = _create_configured_driver(platform, server_url, aegis_config)
    try:
        login_page = LoginScreen(driver, platform)
        assert login_page.is_error_displayed() is False

        login_page.login("qa.engineer", "invalid")

        assert login_page.is_error_displayed() is True
        assert "Invalid username or password" in login_page.get_error_text()

        assistant_page = AssistantScreen(driver, platform)
        assert assistant_page.is_displayed(assistant_page.query_input) is False
    finally:
        driver.quit()


@pytest.mark.mobile
@pytest.mark.parametrize("platform", ["android", "ios"])
def test_mobile_swipe_up_and_page_source(
    platform: PlatformSlug,
    mobile_server_url: tuple[str, W3CAppiumHarness | None],
    aegis_config: AegisConfig,
) -> None:
    """Verify W3C touch swipe_up gesture and XML page_source across Android and iOS."""
    server_url, harness = mobile_server_url
    driver = _create_configured_driver(platform, server_url, aegis_config)
    try:
        session_id = driver.session_id
        login_page = LoginScreen(driver, platform)
        login_page.login("qa.engineer", "aegis-pass-123")

        assistant_page = AssistantScreen(driver, platform)
        assert "Welcome, qa.engineer" in assistant_page.get_welcome_text()

        assistant_page.swipe_up(duration_ms=250)

        source_xml = driver.page_source
        root = ET.fromstring(source_xml)
        names = {elem.attrib.get("name") for elem in root.iter() if "name" in elem.attrib}
        assert "assistant_query_input" in names
        assert "assistant_send_button" in names

        if harness is not None:
            snapshot = harness.get_session_snapshot(session_id)
            assert snapshot["scroll_offset_y"] > 0
            screen_node = root.find("Screen")
            assert screen_node is not None
            assert int(screen_node.attrib["scrollOffsetY"]) == snapshot["scroll_offset_y"]
    finally:
        driver.quit()

    if harness is not None:
        action_cmds = [
            cmd
            for cmd in harness.command_log
            if cmd.method == "POST" and cmd.path.endswith("/actions")
        ]
        assert len(action_cmds) == 1
        assert action_cmds[0].status_code == 200
        assert action_cmds[0].body is not None
        pointer_source = action_cmds[0].body["actions"][0]
        assert pointer_source["parameters"]["pointerType"] == "touch"
        assert pointer_source["id"] == "finger"


@pytest.mark.mobile
@pytest.mark.parametrize("platform", ["android", "ios"])
def test_mobile_get_attribute_and_orientation(
    platform: PlatformSlug,
    mobile_server_url: tuple[str, W3CAppiumHarness | None],
    aegis_config: AegisConfig,
) -> None:
    """Verify get_attribute, get_orientation, and set_orientation across Android and iOS."""
    server_url, harness = mobile_server_url
    driver = _create_configured_driver(platform, server_url, aegis_config)
    try:
        login_page = LoginScreen(driver, platform)
        assert login_page.get_attribute(login_page.login_button, "text") == "Sign In"
        assert login_page.get_attribute(login_page.login_button, "enabled") == "true"
        if harness is not None:
            assert (
                login_page.get_attribute(login_page.login_button, "name") == "login_submit_button"
            )

        assert login_page.get_orientation() == "PORTRAIT"
        login_page.set_orientation("LANDSCAPE")
        assert login_page.get_orientation() == "LANDSCAPE"
        if harness is not None:
            assert driver.get_window_rect() == {"width": 844, "height": 390, "x": 0, "y": 0}

        login_page.set_orientation("PORTRAIT")
        assert login_page.get_orientation() == "PORTRAIT"
        if harness is not None:
            assert driver.get_window_rect() == {"width": 390, "height": 844, "x": 0, "y": 0}
    finally:
        driver.quit()


@pytest.mark.mobile
@pytest.mark.parametrize("platform", ["android", "ios"])
def test_mobile_wait_until_invisible(
    platform: PlatformSlug,
    mobile_server_url: tuple[str, W3CAppiumHarness | None],
    aegis_config: AegisConfig,
) -> None:
    """Verify wait_until_invisible returns False while visible and True once dismissed."""
    server_url, _harness = mobile_server_url
    driver = _create_configured_driver(platform, server_url, aegis_config)
    try:
        login_page = LoginScreen(driver, platform)
        assert login_page.wait_until_invisible(login_page.error_banner, timeout_s=1.0) is True

        login_page.login("qa.engineer", "invalid")
        assert login_page.is_error_displayed() is True
        assert login_page.wait_until_invisible(login_page.error_banner, timeout_s=0.15) is False

        login_page.login("qa.engineer", "aegis-pass-123")
        assert login_page.wait_until_invisible(login_page.error_banner, timeout_s=2.0) is True
    finally:
        driver.quit()


@pytest.mark.mobile
def test_driver_factory_build_options_and_validation() -> None:
    """Verify YAML capability loading, Appium Options generation, and mismatch rejection."""
    android_caps = load_mobile_capabilities("android")
    android_opts = DriverFactory.build_options(android_caps)
    assert isinstance(android_opts, UiAutomator2Options)
    android_w3c = android_opts.to_w3c()["capabilities"]["alwaysMatch"]
    assert android_w3c["platformName"] == "Android"
    assert android_w3c["appium:appPackage"] == "com.aegis.assistant"

    ios_caps = load_mobile_capabilities("ios")
    ios_opts = DriverFactory.build_options(ios_caps)
    assert isinstance(ios_opts, XCUITestOptions)
    ios_w3c = ios_opts.to_w3c()["capabilities"]["alwaysMatch"]
    assert ios_w3c["platformName"] == "iOS"
    assert ios_w3c["appium:bundleId"] == "com.aegis.assistant"

    with pytest.raises(ValidationError):
        MobileCapabilities(
            platform_name="Android",
            automation_name="XCUITest",
            device_name="Pixel_8",
            platform_version="14.0",
            app_package_or_bundle="com.aegis.assistant",
            server_url="http://127.0.0.1:4723",
        )

    mismatched_raw = MobileCapabilities.model_construct(
        platform_name="iOS",
        automation_name="UiAutomator2",
        device_name="iPhone 16",
        platform_version="18.0",
        app_package_or_bundle="com.aegis.assistant",
        server_url="http://127.0.0.1:4723",
    )
    with pytest.raises(ValueError, match="Unsupported capability pair"):
        DriverFactory.build_options(mismatched_raw)


@pytest.mark.mobile
def test_mobile_server_url_dual_mode_config(
    monkeypatch: pytest.MonkeyPatch,
    aegis_config: AegisConfig,
) -> None:
    """Verify mobile_server_url yields harness in w3c_harness mode and URL+None in appium mode."""
    live_cfg = aegis_config.model_copy(deep=True)
    monkeypatch.setattr(live_cfg.mobile, "mode", "appium")
    monkeypatch.setattr(live_cfg.mobile, "appium_server_url", "http://127.0.0.1:4799")

    gen = mobile_server_url_fixture.__wrapped__(live_cfg)
    server_url, harness = next(gen)
    assert server_url == "http://127.0.0.1:4799"
    assert harness is None
    with pytest.raises(StopIteration):
        next(gen)

    w3c_cfg = aegis_config.model_copy(deep=True)
    monkeypatch.setattr(w3c_cfg.mobile, "mode", "w3c_harness")
    w3c_gen = mobile_server_url_fixture.__wrapped__(w3c_cfg)
    w3c_url, w3c_instance = next(w3c_gen)
    assert w3c_instance is not None
    assert w3c_url == w3c_instance.base_url
    with pytest.raises(StopIteration):
        next(w3c_gen)


@pytest.mark.mobile
def test_w3c_harness_protocol_endpoints(w3c_harness: W3CAppiumHarness) -> None:
    """Verify /status, implicit polling, window/rect, orientation, source, and actions."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"{w3c_harness.base_url}/status") as resp:
        assert resp.status == 200
        status_payload = json.loads(resp.read().decode("utf-8"))
        assert status_payload["value"]["ready"] is True

    driver = DriverFactory.create_driver(
        "android",
        server_url=w3c_harness.base_url,
        implicit_wait_seconds=0.1,
        command_timeout_seconds=10.0,
    )
    try:
        sid = driver.session_id
        btn = driver.find_element(AppiumBy.ACCESSIBILITY_ID, "login_submit_button")
        assert btn.get_attribute("name") == "login_submit_button"

        t0 = time.monotonic()
        assert driver.find_elements(AppiumBy.ACCESSIBILITY_ID, "nonexistent_elem") == []
        assert time.monotonic() - t0 >= 0.08

        with pytest.raises(NoSuchElementException):
            driver.find_element(AppiumBy.ACCESSIBILITY_ID, "nonexistent_elem")

        # Verify implicit polling succeeds when an element appears before timeout expires.
        driver.implicitly_wait(1.0)
        timer = threading.Timer(
            0.12,
            lambda: w3c_harness.add_virtual_element(
                sid,
                "login",
                "delayed_banner",
                text="Ready after delay",
            ),
        )
        timer.start()
        try:
            delayed = driver.find_element(AppiumBy.ACCESSIBILITY_ID, "delayed_banner")
            assert delayed.text == "Ready after delay"
        finally:
            timer.join(timeout=2.0)

        assert driver.get_window_rect() == {"width": 390, "height": 844, "x": 0, "y": 0}
        assert driver.orientation == "PORTRAIT"
        driver.orientation = "LANDSCAPE"
        assert driver.orientation == "LANDSCAPE"

        root = ET.fromstring(driver.page_source)
        assert root.tag == "AppiumAUT"

        # Verify DELETE /session/{sid}/actions resets active pointer state cleanly.
        req = urllib.request.Request(
            f"{w3c_harness.base_url}/session/{sid}/actions",
            method="DELETE",
        )
        with opener.open(req) as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode("utf-8"))["value"] is None
    finally:
        driver.quit()
