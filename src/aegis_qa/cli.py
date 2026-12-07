"""CLI entrypoint for Aegis QA Platform (`aegis run`, `aegis report`, `aegis doctor`)."""

from __future__ import annotations

import importlib.metadata
import os
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Annotated

import typer

from aegis_qa import __version__
from aegis_qa.config import load_config
from aegis_qa.engine.reporting import generate_json_summary
from aegis_qa.plugins.base import RunSummary, TestRecord

app = typer.Typer(
    name="aegis",
    help="Aegis QA Platform — Multi-domain Test Automation & AI Quality Engineering CLI.",
    no_args_is_help=True,
)

SUITE_MAP: dict[str, tuple[str, str | None]] = {
    "all": ("tests", None),
    "unit": ("tests/unit", "unit"),
    "web": ("tests/web", "web"),
    "api": ("tests/api", "api"),
    "mobile": ("tests/mobile", "mobile"),
    "llm_eval": ("tests/llm_eval", "llm_eval"),
    "ai_safety": ("tests/ai_safety", "ai_safety"),
}

REQUIRED_PACKAGES: tuple[str, ...] = (
    "pydantic",
    "pydantic-settings",
    "pyyaml",
    "typer",
    "structlog",
    "fastapi",
    "uvicorn",
    "httpx",
    "openapi-core",
    "jsonschema",
    "pytest",
    "pytest-xdist",
    "pytest-html",
    "pytest-asyncio",
    "allure-pytest",
    "playwright",
    "Appium-Python-Client",
    "selenium",
    "deepeval",
    "ragas",
    "langsmith",
    "ruff",
    "jinja2",
)


def _parse_junit_xml(junit_path: Path) -> list[TestRecord]:
    """Convert pytest JUnit XML output into a list of TestRecord models."""
    if not junit_path.is_file():
        return []
    tree = ET.parse(junit_path)
    root = tree.getroot()
    records: list[TestRecord] = []

    for testcase in root.iter("testcase"):
        classname = testcase.attrib.get("classname", "")
        name = testcase.attrib.get("name", "unknown")
        nodeid = f"{classname}::{name}" if classname else name
        duration_s = float(testcase.attrib.get("time", "0") or 0.0)

        failure = testcase.find("failure")
        error = testcase.find("error")
        skipped = testcase.find("skipped")

        if failure is not None:
            outcome = "failed"
            error_message = failure.attrib.get("message") or (failure.text or "").strip() or None
        elif error is not None:
            outcome = "error"
            error_message = error.attrib.get("message") or (error.text or "").strip() or None
        elif skipped is not None:
            outcome = "skipped"
            error_message = skipped.attrib.get("message") or None
        else:
            outcome = "passed"
            error_message = None

        records.append(
            TestRecord(
                nodeid=nodeid,
                outcome=outcome,
                duration_s=duration_s,
                error_message=error_message,
            )
        )
    return records


def _check_playwright_chromium() -> tuple[bool, str]:
    """Verify Playwright Chromium binary is installed without launching a browser."""
    try:
        from playwright.sync_api import sync_playwright

        pw = sync_playwright().start()
        try:
            exe_path = Path(pw.chromium.executable_path)
        finally:
            pw.stop()
        if exe_path.is_file():
            return True, str(exe_path)
        return False, f"Chromium executable missing at {exe_path}"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


@app.command()
def version() -> None:
    """Print the current Aegis QA Platform version."""
    typer.echo(f"aegis-qa-platform {__version__}")


@app.command()
def run(
    suite: Annotated[
        str,
        typer.Option(
            "--suite",
            help="Test suite to run: all|unit|web|api|mobile|llm_eval|ai_safety.",
        ),
    ] = "all",
    profile: Annotated[
        str | None,
        typer.Option(
            "--profile",
            help="Configuration profile: default|ci|live (defaults to AEGIS_PROFILE or default).",
        ),
    ] = None,
    workers: Annotated[
        str | None,
        typer.Option(
            "--workers",
            help="pytest-xdist worker count (e.g. auto, 1, 4).",
        ),
    ] = None,
) -> None:
    """Execute a test suite with unified Allure, HTML, and JSON reporting."""
    if suite not in SUITE_MAP:
        choices = ", ".join(SUITE_MAP)
        raise typer.BadParameter(f"Invalid suite '{suite}'. Expected one of: {choices}")

    cfg = load_config(profile=profile)
    effective_workers = workers or cfg.execution.workers
    test_path, marker = SUITE_MAP[suite]

    allure_dir = Path(cfg.reporting.allure_results_dir)
    html_path = Path(cfg.reporting.html_report_path)
    summary_path = Path(cfg.reporting.json_summary_path)

    allure_dir.mkdir(parents=True, exist_ok=True)
    html_path.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["AEGIS_PROFILE"] = cfg.profile
    env["AEGIS_WORKERS"] = effective_workers

    with tempfile.TemporaryDirectory(prefix="aegis-junit-") as tmp_dir:
        junit_path = Path(tmp_dir) / "junit.xml"
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            test_path,
            f"--alluredir={allure_dir}",
            f"--html={html_path}",
            "--self-contained-html",
            "-n",
            effective_workers,
            f"--junitxml={junit_path}",
        ]
        if marker is not None:
            cmd.extend(["-m", marker])

        start = time.monotonic()
        proc = subprocess.run(cmd, env=env, check=False)
        elapsed = time.monotonic() - start

        records = _parse_junit_xml(junit_path)
        summary = generate_json_summary(
            records=records,
            output_path=summary_path,
            profile=cfg.profile,
            duration_s=elapsed,
        )

    typer.echo(
        f"Summary [{summary.profile}]: {summary.passed}/{summary.total} passed "
        f"({summary.pass_rate * 100:.1f}%) in {summary.duration_s:.2f}s -> {summary_path}"
    )
    raise typer.Exit(code=proc.returncode)


@app.command()
def report(
    path: Annotated[
        Path,
        typer.Option(
            "--path",
            help="Path to the JSON run summary file.",
        ),
    ] = Path("artifacts/summary.json"),
) -> None:
    """Display a formatted summary from an Aegis JSON report."""
    if not path.is_file():
        typer.echo(f"Error: Summary file not found at {path}", err=True)
        raise typer.Exit(code=1)

    summary = RunSummary.model_validate_json(path.read_text(encoding="utf-8"))
    typer.echo("Aegis QA Platform — Execution Report")
    typer.echo(f"  Profile     : {summary.profile}")
    typer.echo(f"  Generated   : {summary.generated_at.isoformat()}")
    typer.echo(f"  Total       : {summary.total}")
    typer.echo(f"  Passed      : {summary.passed}")
    typer.echo(f"  Failed      : {summary.failed}")
    typer.echo(f"  Skipped     : {summary.skipped}")
    typer.echo(f"  Pass Rate   : {summary.pass_rate * 100:.1f}%")
    typer.echo(f"  Duration    : {summary.duration_s:.2f}s")

    failures = [r for r in summary.records if r.outcome in {"failed", "error"}]
    if failures:
        typer.echo("  Failures:")
        for record in failures:
            detail = f" — {record.error_message}" if record.error_message else ""
            typer.echo(f"    - {record.nodeid}{detail}")


@app.command()
def doctor(
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Fail if optional external binaries (Playwright Chromium, Node.js) are missing.",
    ),
) -> None:
    """Validate configuration profiles, Python packages, Playwright, and Node toolchain."""
    all_ok = True
    typer.echo("Aegis QA Platform — Environment Doctor")

    typer.echo("\n[Configs]")
    for profile_name in ("default", "ci", "live"):
        try:
            cfg = load_config(profile=profile_name)
            typer.echo(
                f"  [OK] {profile_name}: sut={cfg.sut.host}:{cfg.sut.port}, "
                f"llm={cfg.llm.mode}, mobile={cfg.mobile.mode}"
            )
        except Exception as exc:  # noqa: BLE001
            all_ok = False
            typer.echo(f"  [FAIL] {profile_name}: {exc}")

    typer.echo("\n[Python Packages]")
    for pkg in REQUIRED_PACKAGES:
        try:
            ver = importlib.metadata.version(pkg)
            typer.echo(f"  [OK] {pkg}=={ver}")
        except importlib.metadata.PackageNotFoundError:
            all_ok = False
            typer.echo(f"  [FAIL] {pkg} (not installed)")

    typer.echo("\n[Browser & Node Toolchain]")
    pw_ok, pw_detail = _check_playwright_chromium()
    if pw_ok:
        typer.echo(f"  [OK] playwright chromium: {pw_detail}")
    else:
        status = "FAIL" if strict else "WARN"
        if strict:
            all_ok = False
        typer.echo(f"  [{status}] playwright chromium: {pw_detail}")

    for binary in ("node", "npx"):
        bin_path = shutil.which(binary)
        if bin_path is None:
            status = "FAIL" if strict else "WARN"
            if strict:
                all_ok = False
            typer.echo(f"  [{status}] {binary}: not found in PATH")
            continue
        ver_proc = subprocess.run(
            [bin_path, "--version"], capture_output=True, text=True, check=False
        )
        ver_str = ver_proc.stdout.strip() or "unknown"
        typer.echo(f"  [OK] {binary}: {ver_str} ({bin_path})")

    if not all_ok:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
