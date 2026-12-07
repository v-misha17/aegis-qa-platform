"""Shared pytest fixtures for SUT lifecycle, Playwright browser tracing, and Allure attachments."""

from __future__ import annotations

import os
import re
import socket
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import allure
import httpx
import pytest
import uvicorn
from playwright.sync_api import Browser, BrowserContext, Page, sync_playwright

from aegis_qa.config import AegisConfig, load_config
from aegis_qa.engine.retry import WaitEngine


def _find_free_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral TCP socket on `host` and return the assigned port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return int(sock.getsockname()[1])


def _sanitize_node_name(nodeid: str) -> str:
    """Convert a pytest nodeid into a filesystem-safe artifact filename stem."""
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", nodeid).strip("_")
    return slug or "test"


def _is_allure_active(config: pytest.Config) -> bool:
    """Return True when pytest was invoked with an Allure output directory."""
    try:
        return bool(config.getoption("allure_report_dir", default=None))
    except ValueError:
        return False


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[Any]) -> Iterator[None]:
    """Attach phase test reports (`rep_setup`, `rep_call`, `rep_teardown`) to `item`."""
    outcome = yield
    report = outcome.get_result()
    setattr(item, f"rep_{report.when}", report)


@pytest.fixture(scope="session")
def aegis_config() -> AegisConfig:
    """Load the active configuration profile (defaults to deterministic offline CI)."""
    return load_config(os.environ.get("AEGIS_PROFILE") or "ci")


@pytest.fixture(scope="session")
def sut_base_url(aegis_config: AegisConfig) -> Iterator[str]:
    """Start the FastAPI target SUT on a free ephemeral port for the test session."""
    host = aegis_config.sut.host
    port = _find_free_port(host)
    base_url = f"http://{host}:{port}"
    health_url = f"{base_url}{aegis_config.sut.health_endpoint}"

    uv_config = uvicorn.Config(
        "sut.app:app",
        host=host,
        port=port,
        log_level="warning",
    )
    server = uvicorn.Server(uv_config)
    thread = threading.Thread(target=server.run, name="aegis-sut-uvicorn", daemon=True)
    thread.start()

    try:
        with httpx.Client(trust_env=False, timeout=1.0) as client:

            def _is_healthy() -> bool:
                if not thread.is_alive():
                    return False
                try:
                    response = client.get(health_url)
                    return response.status_code == 200
                except httpx.HTTPError:
                    return False

            WaitEngine().until(
                _is_healthy,
                timeout_s=aegis_config.sut.startup_timeout_seconds,
                poll_s=0.05,
                message=f"Target SUT failed to become healthy at {health_url}",
            )
        yield base_url
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


@pytest.fixture(scope="session")
def pw_browser(aegis_config: AegisConfig) -> Iterator[Browser]:
    """Launch a session-scoped Playwright Chromium browser."""
    playwright = sync_playwright().start()
    browser = playwright.chromium.launch(headless=aegis_config.execution.headless)
    try:
        yield browser
    finally:
        browser.close()
        playwright.stop()


@pytest.fixture
def pw_context(
    pw_browser: Browser,
    aegis_config: AegisConfig,
    request: pytest.FixtureRequest,
) -> Iterator[BrowserContext]:
    """Create an isolated browser context with Playwright tracing and Allure attachment."""
    context = pw_browser.new_context(viewport={"width": 1280, "height": 800})
    context.tracing.start(screenshots=True, snapshots=True, sources=True)
    slug = _sanitize_node_name(request.node.nodeid)
    trace_dir = Path(aegis_config.reporting.artifacts_dir) / "traces"
    trace_path = trace_dir / f"{slug}.zip"

    try:
        yield context
    finally:
        trace_dir.mkdir(parents=True, exist_ok=True)
        context.tracing.stop(path=str(trace_path))
        if _is_allure_active(request.config) and trace_path.is_file():
            allure.attach.file(
                str(trace_path),
                name=f"trace-{slug}",
                attachment_type=allure.attachment_type.ZIP,
            )
        context.close()


@pytest.fixture
def page(
    pw_context: BrowserContext,
    aegis_config: AegisConfig,
    request: pytest.FixtureRequest,
) -> Iterator[Page]:
    """Provide a Playwright page and capture screenshots + Allure attachments on failure."""
    pw_page = pw_context.new_page()
    slug = _sanitize_node_name(request.node.nodeid)
    screenshot_dir = Path(aegis_config.reporting.artifacts_dir) / "screenshots"
    screenshot_path = screenshot_dir / f"{slug}.png"

    try:
        yield pw_page
    finally:
        rep_call = getattr(request.node, "rep_call", None)
        rep_setup = getattr(request.node, "rep_setup", None)
        failed = bool((rep_call and rep_call.failed) or (rep_setup and rep_setup.failed))
        if failed and not pw_page.is_closed():
            screenshot_dir.mkdir(parents=True, exist_ok=True)
            pw_page.screenshot(path=str(screenshot_path), full_page=True)
            if _is_allure_active(request.config) and screenshot_path.is_file():
                allure.attach.file(
                    str(screenshot_path),
                    name=f"failure-screenshot-{slug}",
                    attachment_type=allure.attachment_type.PNG,
                )
        if not pw_page.is_closed():
            pw_page.close()
