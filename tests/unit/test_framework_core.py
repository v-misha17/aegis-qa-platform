"""Unit tests for core Aegis QA framework components."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from aegis_qa.cli import app
from aegis_qa.config import AegisConfig, load_config
from aegis_qa.engine.dashboard import render_executive_dashboard
from aegis_qa.engine.logging import configure_logging, scrub_sensitive_text
from aegis_qa.engine.reporting import JsonSummaryPlugin, generate_json_summary
from aegis_qa.engine.retry import WaitEngine, retry_with_backoff
from aegis_qa.plugins.base import RunSummary, TestRecord
from aegis_qa.plugins.registry import PluginRegistry, build_default_registry


@pytest.mark.unit
def test_config_layering_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify default, ci, and live YAML profile layering."""
    for var in (
        "AEGIS_PROFILE",
        "AEGIS_LLM_MODE",
        "AEGIS_MOBILE_MODE",
        "AEGIS_SUT_PORT",
        "AEGIS_WORKERS",
    ):
        monkeypatch.delenv(var, raising=False)

    default_cfg = load_config("default")
    assert default_cfg.profile == "default"
    assert default_cfg.sut.port == 18080
    assert default_cfg.retry.jitter is True
    assert default_cfg.reporting.json_summary_path == "artifacts/summary.json"

    ci_cfg = load_config("ci")
    assert ci_cfg.profile == "ci"
    assert ci_cfg.sut.port == 0
    assert ci_cfg.retry.jitter is False
    assert ci_cfg.llm.mode == "local"
    assert ci_cfg.mobile.mode == "w3c_harness"
    assert ci_cfg.execution.browser == "chromium"

    live_cfg = load_config("live")
    assert live_cfg.profile == "live"
    assert live_cfg.execution.workers == "1"
    assert live_cfg.execution.headless is False
    assert live_cfg.llm.mode == "live"
    assert live_cfg.mobile.mode == "appium"


@pytest.mark.unit
def test_config_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify AEGIS_* environment variables override YAML values."""
    monkeypatch.setenv("AEGIS_PROFILE", "ci")
    monkeypatch.setenv("AEGIS_LLM_MODE", "live")
    monkeypatch.setenv("AEGIS_MOBILE_MODE", "appium")
    monkeypatch.setenv("AEGIS_SUT_PORT", "19090")
    monkeypatch.setenv("AEGIS_WORKERS", "4")

    cfg = load_config()
    assert cfg.profile == "ci"
    assert cfg.llm.mode == "live"
    assert cfg.mobile.mode == "appium"
    assert cfg.sut.port == 19090
    assert cfg.execution.workers == "4"


@pytest.mark.unit
def test_plugin_registry_lifecycle_and_validation() -> None:
    """Verify PluginRegistry registration, listing, hook dispatch, and duplicate guard."""

    class RecordingPlugin:
        name = "recorder"

        def __init__(self) -> None:
            self.events: list[str] = []

        def on_session_start(self, cfg: AegisConfig) -> None:
            self.events.append(f"start:{cfg.profile}")

        def on_test_result(self, record: TestRecord) -> None:
            self.events.append(f"result:{record.nodeid}:{record.outcome}")

        def on_session_end(self, summary: RunSummary) -> None:
            self.events.append(f"end:{summary.passed}/{summary.total}")

    registry = PluginRegistry()
    plugin = RecordingPlugin()
    registry.register(plugin)
    assert registry.list_plugins() == ["recorder"]

    with pytest.raises(ValueError, match="already registered"):
        registry.register(plugin)

    cfg = load_config("ci")
    rec = TestRecord(nodeid="tests/unit/test_x.py::test_ok", outcome="passed", duration_s=0.1)
    summary = RunSummary(profile="ci", total=1, passed=1, failed=0, skipped=0, pass_rate=1.0)

    registry.emit("on_session_start", cfg)
    registry.emit("on_test_result", rec)
    registry.emit("on_session_end", summary)

    assert plugin.events == [
        "start:ci",
        "result:tests/unit/test_x.py::test_ok:passed",
        "end:1/1",
    ]


@pytest.mark.unit
def test_retry_with_backoff_recovers_and_exhausts() -> None:
    """Verify retry_with_backoff retries transient errors and re-raises on exhaustion."""
    attempts = {"count": 0}

    @retry_with_backoff(max_attempts=3, base_delay_s=0.001, max_delay_s=0.01, jitter=False)
    def flaky() -> str:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise RuntimeError("transient")
        return "recovered"

    assert flaky() == "recovered"
    assert attempts["count"] == 3

    fail_count = {"count": 0}

    @retry_with_backoff(
        max_attempts=2,
        base_delay_s=0.001,
        exceptions=(ValueError,),
    )
    def always_fails() -> None:
        fail_count["count"] += 1
        raise ValueError("permanent")

    with pytest.raises(ValueError, match="permanent"):
        always_fails()
    assert fail_count["count"] == 2


@pytest.mark.unit
def test_wait_engine_until_pass_and_timeout() -> None:
    """Verify WaitEngine.until returns on success and raises TimeoutError on expiry."""
    engine = WaitEngine()
    ticks = {"n": 0}

    def becomes_ready() -> str | None:
        ticks["n"] += 1
        return "ready" if ticks["n"] >= 3 else None

    assert engine.until(becomes_ready, timeout_s=0.5, poll_s=0.005) == "ready"
    assert ticks["n"] == 3

    with pytest.raises(TimeoutError, match="never became ready"):
        engine.until(
            lambda: None,
            timeout_s=0.03,
            poll_s=0.005,
            message="Condition never became ready",
        )


@pytest.mark.unit
def test_scrub_sensitive_text_and_json_logging(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify sensitive tokens, API keys, and SSNs are redacted in text and JSON logs."""
    secrets = [
        "ghp_1234567890abcdef",
        "gho_9876543210zyxwvu",
        "sk-proj-secret123456",
        "AKIAIOSFODNN7EXAMPLE",
        "123-45-6789",
        "my-secret-github-token-val",
        "super-secret-openai-val",
        "jwt-bearer-secret-xyz",
    ]
    raw = (
        f"github_token={secrets[5]} "
        f"OPENAI_API_KEY={secrets[6]} "
        f"Authorization: Bearer {secrets[7]} "
        f"tok1={secrets[0]} tok2={secrets[1]} tok3={secrets[2]} aws={secrets[3]} ssn={secrets[4]}"
    )
    scrubbed = scrub_sensitive_text(raw)
    for secret in secrets:
        assert secret not in scrubbed
    assert "[REDACTED]" in scrubbed

    logger = configure_logging(json_output=True, log_level="INFO")
    logger.info(
        "auth_check",
        github_token="ghp_nestedsecret1234",
        OPENAI_API_KEY="sk-nestedkey1234",
        headers={"Authorization": "Bearer secret-bearer-999"},
        notes=["ssn=123-45-6789", "aws=AKIAIOSFODNN7EXAMPLE"],
        safe_field="visible_value",
    )

    captured = capsys.readouterr().out.strip().splitlines()
    assert len(captured) == 1
    payload = json.loads(captured[0])
    serialized = json.dumps(payload)

    for leaked in (
        "ghp_nestedsecret1234",
        "sk-nestedkey1234",
        "secret-bearer-999",
        "123-45-6789",
        "AKIAIOSFODNN7EXAMPLE",
    ):
        assert leaked not in serialized
    assert payload["safe_field"] == "visible_value"
    assert payload["event"] == "auth_check"


@pytest.mark.unit
def test_generate_json_summary_and_plugin(tmp_path: Path) -> None:
    """Verify generate_json_summary and JsonSummaryPlugin persist valid RunSummary JSON."""
    output_file = tmp_path / "artifacts" / "summary.json"
    records = [
        TestRecord(nodeid="tests/unit/a.py::test_1", outcome="passed", duration_s=0.12),
        TestRecord(
            nodeid="tests/unit/a.py::test_2",
            outcome="failed",
            duration_s=0.08,
            error_message="AssertionError: expected 1 == 2",
        ),
        TestRecord(nodeid="tests/unit/a.py::test_3", outcome="skipped", duration_s=0.0),
    ]

    summary = generate_json_summary(records, output_file, profile="ci", duration_s=0.25)
    assert output_file.is_file()
    assert summary.total == 3
    assert summary.passed == 1
    assert summary.failed == 1
    assert summary.skipped == 1
    assert summary.pass_rate == pytest.approx(0.3333, abs=1e-4)

    loaded = RunSummary.model_validate_json(output_file.read_text(encoding="utf-8"))
    assert loaded.profile == "ci"
    assert len(loaded.records) == 3

    plugin_out = tmp_path / "plugin_summary.json"
    plugin = JsonSummaryPlugin(output_path=plugin_out)
    plugin.on_session_start(load_config("ci"))
    plugin.on_test_result(records[0])
    plugin.on_session_end(RunSummary(profile="ci", duration_s=0.12))
    assert plugin_out.is_file()
    plugin_loaded = RunSummary.model_validate_json(plugin_out.read_text(encoding="utf-8"))
    assert plugin_loaded.total == 1
    assert plugin_loaded.passed == 1


@pytest.mark.unit
def test_cli_doctor_and_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `aegis doctor` and `aegis report` CLI commands via CliRunner."""
    runner = CliRunner()

    doctor_result = runner.invoke(app, ["doctor"])
    assert doctor_result.exit_code == 0, doctor_result.output
    assert "Environment Doctor" in doctor_result.output
    assert "[OK] ci:" in doctor_result.output

    summary_path = tmp_path / "summary.json"
    generate_json_summary(
        records=[
            TestRecord(
                nodeid="tests/unit/t.py::test_pass",
                outcome="passed",
                duration_s=0.05,
                markers=["unit"],
            ),
            TestRecord(
                nodeid="tests/unit/t.py::test_fail",
                outcome="failed",
                duration_s=0.02,
                markers=["unit"],
                error_message="boom",
            ),
        ],
        output_path=summary_path,
        profile="ci",
        duration_s=0.07,
    )

    monkeypatch.chdir(tmp_path)
    report_result = runner.invoke(app, ["report", "--path", str(summary_path), "--html"])
    assert report_result.exit_code == 0
    assert "Profile     : ci" in report_result.output
    assert "Passed      : 1" in report_result.output
    assert "Failed      : 1" in report_result.output
    assert "tests/unit/t.py::test_fail" in report_result.output
    rendered_html = tmp_path / "artifacts" / "report.html"
    assert rendered_html.is_file()
    assert "Executive Quality Engineering Dashboard" in rendered_html.read_text(encoding="utf-8")

    missing_result = runner.invoke(app, ["report", "--path", str(tmp_path / "missing.json")])
    assert missing_result.exit_code == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_async_retry_with_backoff_recovers_and_exhausts() -> None:
    """Verify async retry_with_backoff retries transient errors and re-raises on exhaustion."""
    attempts = {"count": 0}

    @retry_with_backoff(max_attempts=3, base_delay_s=0.001, max_delay_s=0.01, jitter=False)
    async def flaky_async() -> str:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise RuntimeError("transient-async")
        return "async-recovered"

    assert await flaky_async() == "async-recovered"
    assert attempts["count"] == 3

    fail_count = {"count": 0}

    @retry_with_backoff(
        max_attempts=2,
        base_delay_s=0.001,
        exceptions=(ConnectionError,),
    )
    async def always_fails_async() -> None:
        fail_count["count"] += 1
        raise ConnectionError("permanent-async")

    with pytest.raises(ConnectionError, match="permanent-async"):
        await always_fails_async()
    assert fail_count["count"] == 2


@pytest.mark.unit
def test_plugin_registry_type_error_and_missing_hook_attribute_error() -> None:
    """Verify PluginRegistry rejects non-protocol objects and missing hook methods."""
    registry = PluginRegistry()

    with pytest.raises(TypeError, match="AegisPlugin protocol"):
        registry.register(object())  # type: ignore[arg-type]

    class MinimalPlugin:
        name = "minimal"

        def on_session_start(self, cfg: AegisConfig) -> None:
            del cfg

        def on_test_result(self, record: TestRecord) -> None:
            del record

        def on_session_end(self, summary: RunSummary) -> None:
            del summary

    registry.register(MinimalPlugin())
    with pytest.raises(AttributeError, match="does not implement hook 'on_unknown_hook'"):
        registry.emit("on_unknown_hook")

    default_registry = build_default_registry(load_config("ci"))
    assert "json_summary" in default_registry.list_plugins()


@pytest.mark.unit
def test_wait_engine_until_validates_timeout_and_poll_interval() -> None:
    """Verify WaitEngine.until raises ValueError on negative timeout or non-positive poll."""
    engine = WaitEngine()

    with pytest.raises(ValueError, match="timeout_s"):
        engine.until(lambda: True, timeout_s=-0.1, poll_s=0.01)

    with pytest.raises(ValueError, match="poll_s"):
        engine.until(lambda: True, timeout_s=0.1, poll_s=0.0)

    with pytest.raises(ValueError, match="poll_s"):
        engine.until(lambda: True, timeout_s=0.1, poll_s=-0.05)


@pytest.mark.unit
def test_render_executive_dashboard_with_and_without_ai_eval_files(tmp_path: Path) -> None:
    """Verify Jinja2 Executive Dashboard renders KPIs, domains, markers, and AI eval sections."""
    records = [
        TestRecord(
            nodeid="tests/unit/test_core.py::test_cfg",
            outcome="passed",
            duration_s=0.04,
            markers=["unit"],
        ),
        TestRecord(
            nodeid="tests/web/test_portal.py::test_login",
            outcome="passed",
            duration_s=0.82,
            markers=["web"],
        ),
        TestRecord(
            nodeid="tests/api/test_contract.py::test_chat",
            outcome="failed",
            duration_s=0.15,
            markers=["api"],
            error_message="AssertionError: status 500 != 200",
        ),
        TestRecord(
            nodeid="tests/ai_safety/test_pii.py::test_redaction",
            outcome="passed",
            duration_s=0.11,
            markers=["ai_safety"],
        ),
        TestRecord(
            nodeid="tests/llm_eval/test_rag.py::test_ragas",
            outcome="passed",
            duration_s=0.22,
            markers=["llm_eval"],
        ),
    ]
    summary = RunSummary(
        profile="ci",
        total=5,
        passed=4,
        failed=1,
        skipped=0,
        duration_s=1.34,
        pass_rate=0.8,
        records=records,
    )

    promptfoo_file = tmp_path / "promptfoo-results.json"
    promptfoo_file.write_text(
        json.dumps(
            {
                "evalId": "eval-unit-001",
                "results": {
                    "timestamp": "2026-12-07T10:00:00Z",
                    "prompts": [
                        {
                            "provider": "aegis-local-rag",
                            "metrics": {
                                "assertPassCount": 12,
                                "assertFailCount": 0,
                                "totalLatencyMs": 420,
                            },
                        }
                    ],
                    "stats": {"successes": 4, "failures": 0, "errors": 0},
                    "results": [],
                },
            }
        ),
        encoding="utf-8",
    )

    langsmith_file = tmp_path / "langsmith_traces.json"
    langsmith_file.write_text(
        json.dumps(
            {
                "experiment_name": "aegis-rag-eval-unit",
                "mode": "local",
                "dataset_size": 4,
                "mean_scores": {
                    "groundedness": 0.95,
                    "citation_match": 1.0,
                },
                "runs": [{"run_id": "r1", "error": None}],
            }
        ),
        encoding="utf-8",
    )

    full_html = tmp_path / "report_full.html"
    returned_path = render_executive_dashboard(
        summary=summary,
        output_path=full_html,
        promptfoo_path=promptfoo_file,
        langsmith_path=langsmith_file,
    )
    assert returned_path == full_html
    html_text = full_html.read_text(encoding="utf-8")
    assert "Executive Quality Engineering Dashboard" in html_text
    assert "80.0%" in html_text
    assert "tests/api/test_contract.py::test_chat" in html_text
    assert "AssertionError: status 500 != 200" in html_text
    assert "ai_safety" in html_text
    assert "llm_eval" in html_text
    assert "eval-unit-001" in html_text
    assert "aegis-rag-eval-unit" in html_text
    assert "0.95" in html_text

    minimal_html = tmp_path / "report_minimal.html"
    render_executive_dashboard(summary=summary, output_path=minimal_html)
    minimal_text = minimal_html.read_text(encoding="utf-8")
    assert "Not run in this invocation" in minimal_text
