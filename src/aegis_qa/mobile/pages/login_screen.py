"""Cross-platform Login screen Page Object."""

from __future__ import annotations

from appium.webdriver.common.appiumby import AppiumBy

from aegis_qa.mobile.pages.mobile_base import LocatorMap, MobileBasePage


class LoginScreen(MobileBasePage):
    """Appium Page Object for the Aegis Mobile Login screen."""

    username_input: LocatorMap = {
        "android": (AppiumBy.ACCESSIBILITY_ID, "login_username_input"),
        "ios": (
            AppiumBy.IOS_PREDICATE,
            'name == "login_username_input" AND type == "XCUIElementTypeTextField"',
        ),
    }
    password_input: LocatorMap = {
        "android": (AppiumBy.ACCESSIBILITY_ID, "login_password_input"),
        "ios": (
            AppiumBy.IOS_PREDICATE,
            'name == "login_password_input" AND type == "XCUIElementTypeSecureTextField"',
        ),
    }
    login_button: LocatorMap = {
        "android": (AppiumBy.ACCESSIBILITY_ID, "login_submit_button"),
        "ios": (
            AppiumBy.IOS_PREDICATE,
            'name == "login_submit_button" AND type == "XCUIElementTypeButton"',
        ),
    }
    error_banner: LocatorMap = {
        "android": (AppiumBy.ACCESSIBILITY_ID, "login_error_banner"),
        "ios": (AppiumBy.IOS_PREDICATE, 'name == "login_error_banner"'),
    }

    def login(self, username: str, password: str) -> None:
        """Fill username and password and tap the Sign In button."""
        self.type_text(self.username_input, username)
        self.type_text(self.password_input, password)
        self.tap(self.login_button)

    def is_error_displayed(self) -> bool:
        """Return True if the login error banner is currently displayed."""
        return self.is_displayed(self.error_banner)

    def get_error_text(self) -> str:
        """Return the text displayed in the login error banner."""
        return self.get_text(self.error_banner)
