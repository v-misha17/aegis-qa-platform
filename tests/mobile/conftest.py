"""Pytest fixtures for Appium mobile W3C harness tests."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from aegis_qa.mobile.w3c_harness import W3CAppiumHarness


@pytest.fixture
def w3c_harness() -> Iterator[W3CAppiumHarness]:
    """Start an isolated W3CAppiumHarness instance for a single test."""
    with W3CAppiumHarness() as harness:
        yield harness
