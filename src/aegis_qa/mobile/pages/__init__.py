"""Cross-platform Android/iOS Appium Page Object Model classes."""

from aegis_qa.mobile.pages.assistant_screen import AssistantScreen
from aegis_qa.mobile.pages.login_screen import LoginScreen
from aegis_qa.mobile.pages.mobile_base import LocatorMap, MobileBasePage

__all__ = [
    "AssistantScreen",
    "LocatorMap",
    "LoginScreen",
    "MobileBasePage",
]
