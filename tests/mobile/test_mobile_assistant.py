"""Appium Android & iOS POM tests executed end-to-end against W3CAppiumHarness."""

from __future__ import annotations

import base64
import json
import urllib.request
from typing import Literal

import pytest
from appium.options.android import UiAutomator2Options
from appium.options.ios import XCUITestOptions
from appium.webdriver.common.appiumby import AppiumBy
from pydantic import ValidationError
from selenium.common.exceptions import NoSuchElementException

from aegis_qa.mobile.driver_factory import (
    DriverFactory,
    MobileCapabilities,
    load_mobile_capabilities,
)
from aegis_qa.mobile.pages import AssistantScreen, LoginScreen
from aegis_qa.mobile.w3c_harness import W3CAppiumHarness

pytestmark = pytest.mark.mobile


@pytest.mark.mobile
@pytest.mark.parametrize("platform", ["android", "ios"])
def test_mobile_login_and_assistant_flow(
    platform: Literal["android", "ios"],
    w3c_harness: W3CAppiumHarness,
) -> None:
    """Verify full W3C Appium session lifecycle, login, RAG query, citations, and screenshot."""
    driver = DriverFactory.create_driver(platform, server_url=w3c_harness.base_url)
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

    session_cmds = [
        cmd
        for cmd in w3c_harness.command_log
        if cmd.method == "POST" and cmd.path == "/session"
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
        for cmd in w3c_harness.command_log
        if cmd.method == "POST" and cmd.path.endswith("/element")
    ]
    assert len(element_cmds) >= 6
    assert all(
        cmd.body is not None and cmd.body["using"] == expected_using for cmd in element_cmds
    )

    paths = [cmd.path for cmd in w3c_harness.command_log]
    assert any(p.endswith("/value") for p in paths)
    assert any(p.endswith("/clear") for p in paths)
    assert any(p.endswith("/click") for p in paths)
    assert any(p.endswith("/text") for p in paths)
    assert any(p.endswith("/screenshot") for p in paths)
    assert any(
        cmd.method == "DELETE" and cmd.path.startswith("/session/") and cmd.status_code == 200
        for cmd in w3c_harness.command_log
    )


@pytest.mark.mobile
@pytest.mark.parametrize("platform", ["android", "ios"])
def test_mobile_invalid_login_shows_error_banner(
    platform: Literal["android", "ios"],
    w3c_harness: W3CAppiumHarness,
) -> None:
    """Verify invalid credentials keep user on login screen and display error banner."""
    driver = DriverFactory.create_driver(platform, server_url=w3c_harness.base_url)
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
def test_w3c_harness_protocol_endpoints(w3c_harness: W3CAppiumHarness) -> None:
    """Verify /status, timeouts, attributes, find_elements, and 404 no-such-element behavior."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"{w3c_harness.base_url}/status") as resp:
        assert resp.status == 200
        status_payload = json.loads(resp.read().decode("utf-8"))
        assert status_payload["value"]["ready"] is True

    driver = DriverFactory.create_driver("android", server_url=w3c_harness.base_url)
    try:
        driver.implicitly_wait(0.05)
        btn = driver.find_element(AppiumBy.ACCESSIBILITY_ID, "login_submit_button")
        assert btn.get_attribute("name") == "login_submit_button"
        assert driver.find_elements(AppiumBy.ACCESSIBILITY_ID, "nonexistent_elem") == []

        with pytest.raises(NoSuchElementException):
            driver.find_element(AppiumBy.ACCESSIBILITY_ID, "nonexistent_elem")
    finally:
        driver.quit()
