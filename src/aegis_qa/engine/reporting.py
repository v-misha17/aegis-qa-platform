"""Unified JSON test summary generator and reporting lifecycle plugin."""

from __future__ import annotations

from pathlib import Path

from aegis_qa.config import AegisConfig
from aegis_qa.engine.dashboard import render_executive_dashboard
from aegis_qa.plugins.base import RunSummary, TestRecord

__all__ = [
    "JsonSummaryPlugin",
    "generate_json_summary",
    "render_executive_dashboard",
]


def _write_summary(summary: RunSummary, output_path: Path) -> RunSummary:
    """Persist `summary` JSON to `output_path` and return it."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    return summary


def generate_json_summary(
    records: list[TestRecord],
    output_path: Path,
    profile: str = "default",
    duration_s: float = 0.0,
) -> RunSummary:
    """Aggregate test records into a RunSummary and write it to `output_path`."""
    total = len(records)
    passed = sum(1 for r in records if r.outcome == "passed")
    failed = sum(1 for r in records if r.outcome in {"failed", "error"})
    skipped = sum(1 for r in records if r.outcome == "skipped")
    pass_rate = round(passed / total, 4) if total > 0 else 0.0

    summary = RunSummary(
        profile=profile,
        total=total,
        passed=passed,
        failed=failed,
        skipped=skipped,
        duration_s=round(duration_s, 4),
        pass_rate=pass_rate,
        records=records,
    )
    return _write_summary(summary, output_path)


class JsonSummaryPlugin:
    """Aegis plugin that collects TestRecords and writes a JSON RunSummary."""

    name: str = "json_summary"

    def __init__(self, output_path: Path | None = None) -> None:
        self._explicit_output_path = output_path
        self.output_path: Path = output_path or Path("artifacts/summary.json")
        self.profile: str = "default"
        self.records: list[TestRecord] = []

    def on_session_start(self, cfg: AegisConfig) -> None:
        """Reset state and resolve output path from config if not explicitly set."""
        self.records = []
        self.profile = cfg.profile
        if self._explicit_output_path is None:
            self.output_path = Path(cfg.reporting.json_summary_path)

    def on_test_result(self, record: TestRecord) -> None:
        """Record a single test outcome."""
        self.records.append(record)

    def on_session_end(self, summary: RunSummary) -> None:
        """Write the summary JSON using collected records or the provided summary."""
        if summary.records:
            _write_summary(summary, self.output_path)
            return
        generate_json_summary(
            records=list(self.records),
            output_path=self.output_path,
            profile=summary.profile or self.profile,
            duration_s=summary.duration_s,
        )
