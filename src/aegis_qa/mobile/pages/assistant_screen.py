"""Cross-platform AI Assistant screen Page Object."""

from __future__ import annotations

from appium.webdriver.common.appiumby import AppiumBy

from aegis_qa.mobile.pages.mobile_base import LocatorMap, MobileBasePage


class AssistantScreen(MobileBasePage):
    """Appium Page Object for the Aegis Mobile AI Assistant screen."""

    welcome_banner: LocatorMap = {
        "android": (AppiumBy.ACCESSIBILITY_ID, "assistant_welcome_banner"),
        "ios": (AppiumBy.IOS_PREDICATE, 'name == "assistant_welcome_banner"'),
    }
    query_input: LocatorMap = {
        "android": (AppiumBy.ACCESSIBILITY_ID, "assistant_query_input"),
        "ios": (
            AppiumBy.IOS_PREDICATE,
            'name == "assistant_query_input" AND type == "XCUIElementTypeTextField"',
        ),
    }
    send_button: LocatorMap = {
        "android": (AppiumBy.ACCESSIBILITY_ID, "assistant_send_button"),
        "ios": (
            AppiumBy.IOS_PREDICATE,
            'name == "assistant_send_button" AND type == "XCUIElementTypeButton"',
        ),
    }
    answer_text: LocatorMap = {
        "android": (AppiumBy.ACCESSIBILITY_ID, "assistant_answer_text"),
        "ios": (AppiumBy.IOS_PREDICATE, 'name == "assistant_answer_text"'),
    }
    citations_label: LocatorMap = {
        "android": (AppiumBy.ACCESSIBILITY_ID, "assistant_citations_label"),
        "ios": (AppiumBy.IOS_PREDICATE, 'name == "assistant_citations_label"'),
    }

    def get_welcome_text(self) -> str:
        """Return the welcome banner text after authentication."""
        return self.get_text(self.welcome_banner)

    def ask(self, query: str) -> str:
        """Submit `query` to the assistant and return the generated answer text."""
        self.type_text(self.query_input, query)
        self.tap(self.send_button)
        return self.wait_for_non_empty_text(self.answer_text)

    def get_citations(self) -> str:
        """Return the rendered citations text for the latest answer."""
        return self.get_text(self.citations_label)
