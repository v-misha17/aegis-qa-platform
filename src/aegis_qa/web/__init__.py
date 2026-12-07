"""Playwright and Selenium web automation package for the Aegis QA Platform."""

from aegis_qa.web.pages import BasePage, ChatAssistantPage, PortalHomePage
from aegis_qa.web.selenium_adapter import SeleniumPortalPage

__all__ = ["BasePage", "ChatAssistantPage", "PortalHomePage", "SeleniumPortalPage"]
