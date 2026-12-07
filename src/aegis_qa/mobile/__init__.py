"""Appium mobile automation package (DriverFactory, W3C CI harness, and cross-platform POM)."""

from aegis_qa.mobile.driver_factory import (
    DriverFactory,
    MobileCapabilities,
    load_mobile_capabilities,
)
from aegis_qa.mobile.w3c_harness import W3CAppiumHarness, W3CCommandRecord

__all__ = [
    "DriverFactory",
    "MobileCapabilities",
    "W3CAppiumHarness",
    "W3CCommandRecord",
    "load_mobile_capabilities",
]
