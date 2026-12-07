"""Pytest fixtures for Appium mobile W3C harness and live Appium dual-mode tests."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from aegis_qa.config import AegisConfig
from aegis_qa.mobile.w3c_harness import W3CAppiumHarness


@pytest.fixture
def w3c_harness() -> Iterator[W3CAppiumHarness]:
    """Start an isolated W3CAppiumHarness instance for a single test."""
    with W3CAppiumHarness() as harness:
        yield harness


@pytest.fixture
def mobile_server_url(
    aegis_config: AegisConfig,
) -> Iterator[tuple[str, W3CAppiumHarness | None]]:
    """Yield `(server_url, harness)` according to `aegis_config.mobile.mode`."""
    mobile_cfg = aegis_config.mobile
    if mobile_cfg.mode == "w3c_harness":
        with W3CAppiumHarness() as harness:
            yield (harness.base_url, harness)
        return
    if mobile_cfg.mode == "appium":
        yield (mobile_cfg.appium_server_url, None)
        return
    raise ValueError(f"Unsupported mobile.mode: {mobile_cfg.mode!r}")
