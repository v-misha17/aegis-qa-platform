"""Unified Appium DriverFactory and capability models for Android and iOS."""

from __future__ import annotations

from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import yaml
from appium import webdriver
from appium.options.android import UiAutomator2Options
from appium.options.ios import XCUITestOptions
from appium.webdriver.client_config import AppiumClientConfig
from pydantic import BaseModel, Field, model_validator
from selenium.webdriver.common.proxy import Proxy, ProxyType

PlatformSlug = Literal["android", "ios"]

_EXPECTED_AUTOMATION: dict[str, str] = {
    "Android": "UiAutomator2",
    "iOS": "XCUITest",
}


class MobileCapabilities(BaseModel):
    """Typed capability contract loaded from `config/mobile/<platform>.yaml`."""

    platform_name: Literal["Android", "iOS"]
    automation_name: Literal["UiAutomator2", "XCUITest"]
    device_name: str = Field(min_length=1)
    platform_version: str = Field(min_length=1)
    app_package_or_bundle: str = Field(min_length=1)
    server_url: str = Field(min_length=1)
    no_reset: bool = True
    new_command_timeout: int = Field(default=60, ge=1)

    @model_validator(mode="after")
    def _validate_platform_automation_pair(self) -> MobileCapabilities:
        expected = _EXPECTED_AUTOMATION[self.platform_name]
        if self.automation_name != expected:
            raise ValueError(
                f"automation_name {self.automation_name!r} is incompatible with "
                f"platform_name {self.platform_name!r} (expected {expected!r})."
            )
        return self


def _resolve_mobile_config_dir(config_dir: Path | None) -> Path:
    """Resolve `config/mobile` from an explicit directory, CWD, or package root."""
    if config_dir is not None:
        return config_dir
    cwd_dir = Path.cwd() / "config" / "mobile"
    if cwd_dir.is_dir():
        return cwd_dir
    return Path(__file__).resolve().parents[3] / "config" / "mobile"


def load_mobile_capabilities(
    platform: PlatformSlug,
    config_dir: Path | None = None,
) -> MobileCapabilities:
    """Load and validate mobile capabilities for `android` or `ios`."""
    resolved_dir = _resolve_mobile_config_dir(config_dir)
    candidate = resolved_dir / f"{platform}.yaml"
    if not candidate.is_file() and (resolved_dir / "mobile" / f"{platform}.yaml").is_file():
        candidate = resolved_dir / "mobile" / f"{platform}.yaml"
    if not candidate.is_file():
        raise FileNotFoundError(f"Mobile capabilities file not found: {candidate}")

    raw = yaml.safe_load(candidate.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {candidate}, got {type(raw).__name__}")
    return MobileCapabilities.model_validate(raw)


class DriverFactory:
    """Builds Appium W3C options and creates `appium.webdriver.Remote` sessions."""

    @staticmethod
    def build_options(caps: MobileCapabilities) -> UiAutomator2Options | XCUITestOptions:
        """Convert `MobileCapabilities` into real `UiAutomator2Options` or `XCUITestOptions`."""
        expected = _EXPECTED_AUTOMATION.get(caps.platform_name)
        if expected is None or caps.automation_name != expected:
            raise ValueError(
                f"Unsupported capability pair: {caps.platform_name!r} / {caps.automation_name!r}"
            )

        if caps.platform_name == "Android":
            options: UiAutomator2Options | XCUITestOptions = UiAutomator2Options()
            options.app_package = caps.app_package_or_bundle
        else:
            options = XCUITestOptions()
            options.bundle_id = caps.app_package_or_bundle

        options.automation_name = caps.automation_name
        options.device_name = caps.device_name
        options.platform_version = caps.platform_version
        options.no_reset = caps.no_reset
        options.new_command_timeout = caps.new_command_timeout
        return options

    @staticmethod
    def create_driver(
        platform: PlatformSlug,
        server_url: str | None = None,
        config_dir: Path | None = None,
        implicit_wait_seconds: float | None = None,
        command_timeout_seconds: float | None = None,
    ) -> webdriver.Remote:
        """Create a live `appium.webdriver.Remote` session against `server_url` or config URL."""
        caps = load_mobile_capabilities(platform, config_dir=config_dir)
        options = DriverFactory.build_options(caps)
        effective_url = server_url or caps.server_url
        hostname = (urlparse(effective_url).hostname or "").lower()
        client_config: AppiumClientConfig | None = None
        if hostname in {"127.0.0.1", "localhost", "::1"}:
            # Loopback Appium/W3C endpoints must bypass corporate/sandbox HTTP_PROXY vars.
            client_config = AppiumClientConfig(
                remote_server_addr=effective_url,
                proxy=Proxy({"proxyType": ProxyType.DIRECT}),
                timeout=command_timeout_seconds,
            )
        elif command_timeout_seconds is not None:
            client_config = AppiumClientConfig(
                remote_server_addr=effective_url,
                timeout=command_timeout_seconds,
            )
        driver = webdriver.Remote(
            command_executor=effective_url,
            options=options,
            client_config=client_config,
        )
        if implicit_wait_seconds is not None:
            driver.implicitly_wait(implicit_wait_seconds)
        return driver
