"""Shared pytest fixtures, plugin/logging wiring, and Playwright/SUT lifecycle hooks."""

from __future__ import annotations

import os
import re
import shutil
import socket
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import allure
import httpx
import pytest
import uvicorn
from playwright.sync_api import Browser, BrowserContext, Page, sync_playwright

from aegis_qa.config import AegisConfig, load_config
from aegis_qa.engine.logging import configure_logging
from aegis_qa.engine.retry import WaitEngine
from aegis_qa.plugins.base import RunSummary, TestRecord
from aegis_qa.plugins.registry import PluginRegistry, build_default_registry


@dataclass
class _AegisSessionState:
    """Per-process pytest session state for plugin hooks and xdist record aggregation."""

    cfg: AegisConfig
    is_worker: bool
    worker_id: str
    worker_records_dir: Path
    registry: PluginRegistry | None = None
    worker_records: list[TestRecord] = field(default_factory=list)
    recorded_nodeids: set[str] = field(default_factory=set)
    start_time: float = field(default_factory=time.monotonic)


def _find_free_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral TCP socket on `host` and return the assigned port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return int(sock.getsockname()[1])


def _is_port_available(host: str, port: int) -> bool:
    """Return True when `host:port` can be bound locally."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
        return True


def _is_sut_healthy(health_url: str) -> bool:
    """Return True when an external SUT responds HTTP 200 at `health_url`."""
    try:
        with httpx.Client(trust_env=False, timeout=1.0) as client:
            response = client.get(health_url)
            return response.status_code == 200
    except httpx.HTTPError:
        return False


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


def _extract_error_message(report: pytest.TestReport) -> str | None:
    """Extract a concise failure or skip reason from a pytest TestReport."""
    if report.failed:
        text = getattr(report, "longreprtext", "") or str(report.longrepr or "")
        return text.strip() or None
    if report.skipped:
        longrepr = report.longrepr
        if isinstance(longrepr, tuple) and len(longrepr) >= 3:
            return str(longrepr[2]).strip() or None
        if longrepr:
            return str(longrepr).strip() or None
    return None


def pytest_configure(config: pytest.Config) -> None:
    """Initialize Aegis PluginRegistry and xdist worker coordination state."""
    cfg = load_config(os.environ.get("AEGIS_PROFILE") or "ci")
    is_worker = hasattr(config, "workerinput")
    worker_id = str(config.workerinput.get("workerid", "worker")) if is_worker else "controller"
    worker_records_dir = Path(cfg.reporting.artifacts_dir).resolve() / ".worker_records"
    collectonly = bool(getattr(config.option, "collectonly", False))

    registry: PluginRegistry | None = None
    if not is_worker:
        if not collectonly:
            shutil.rmtree(worker_records_dir, ignore_errors=True)
        registry = build_default_registry(cfg)

    config._aegis_state = _AegisSessionState(  # type: ignore[attr-defined]
        cfg=cfg,
        is_worker=is_worker,
        worker_id=worker_id,
        worker_records_dir=worker_records_dir,
        registry=registry,
    )


def pytest_sessionstart(session: pytest.Session) -> None:
    """Configure structured JSON logging and emit plugin session-start hook."""
    state: _AegisSessionState | None = getattr(session.config, "_aegis_state", None)
    if state is None:
        return
    configure_logging(json_output=True, log_level=state.cfg.execution.log_level)
    state.start_time = time.monotonic()
    if not state.is_worker and state.registry is not None:
        state.registry.emit("on_session_start", state.cfg)


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[Any]) -> Iterator[None]:
    """Attach phase test reports (`rep_setup`, `rep_call`, `rep_teardown`) and record outcomes."""
    outcome = yield
    report = outcome.get_result()
    setattr(item, f"rep_{report.when}", report)

    state: _AegisSessionState | None = getattr(item.config, "_aegis_state", None)
    if state is None:
        return

    should_record = report.when == "call" or (
        report.when == "setup" and report.outcome in {"failed", "skipped"}
    )
    if not should_record or item.nodeid in state.recorded_nodeids:
        return

    state.recorded_nodeids.add(item.nodeid)
    outcome_str = (
        "error" if (report.when == "setup" and report.outcome == "failed") else report.outcome
    )
    markers = list(dict.fromkeys(m.name for m in item.iter_markers()))
    record = TestRecord(
        nodeid=item.nodeid,
        outcome=outcome_str,
        duration_s=round(float(getattr(report, "duration", 0.0)), 6),
        markers=markers,
        error_message=_extract_error_message(report),
    )

    if state.is_worker:
        state.worker_records.append(record)
    elif state.registry is not None:
        state.registry.emit("on_test_result", record)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Flush xdist worker records or merge them on the controller into summary.json."""
    del exitstatus
    state: _AegisSessionState | None = getattr(session.config, "_aegis_state", None)
    if state is None or bool(getattr(session.config.option, "collectonly", False)):
        return

    if state.is_worker:
        if state.worker_records:
            state.worker_records_dir.mkdir(parents=True, exist_ok=True)
            worker_file = state.worker_records_dir / f"{state.worker_id}.jsonl"
            payload = "\n".join(rec.model_dump_json() for rec in state.worker_records) + "\n"
            worker_file.write_text(payload, encoding="utf-8")
        return

    if state.registry is None:
        return

    if state.worker_records_dir.is_dir():
        for jsonl_file in sorted(state.worker_records_dir.glob("*.jsonl")):
            for line in jsonl_file.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped:
                    state.registry.emit("on_test_result", TestRecord.model_validate_json(stripped))
        shutil.rmtree(state.worker_records_dir, ignore_errors=True)

    duration_s = round(max(0.0, time.monotonic() - state.start_time), 4)
    state.registry.emit(
        "on_session_end",
        RunSummary(profile=state.cfg.profile, duration_s=duration_s),
    )


@pytest.fixture(scope="session")
def aegis_config() -> AegisConfig:
    """Load the active configuration profile (defaults to deterministic offline CI)."""
    return load_config(os.environ.get("AEGIS_PROFILE") or "ci")


@pytest.fixture(scope="session")
def sut_base_url(aegis_config: AegisConfig) -> Iterator[str]:
    """Provide external `AEGIS_SUT_URL`/live SUT URL or start local FastAPI SUT."""
    external_url = os.environ.get("AEGIS_SUT_URL", "").strip()
    if external_url:
        yield external_url.rstrip("/")
        return

    host = aegis_config.sut.host
    configured_port = aegis_config.sut.port
    health_endpoint = aegis_config.sut.health_endpoint

    if configured_port > 0 and aegis_config.profile == "live":
        candidate_url = f"http://{host}:{configured_port}"
        if _is_sut_healthy(f"{candidate_url}{health_endpoint}"):
            yield candidate_url
            return
        port = (
            configured_port if _is_port_available(host, configured_port) else _find_free_port(host)
        )
    else:
        port = _find_free_port(host)

    base_url = f"http://{host}:{port}"
    health_url = f"{base_url}{health_endpoint}"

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
