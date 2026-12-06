"""Plugin protocol and lifecycle data models."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, ClassVar, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from aegis_qa.config import AegisConfig


class TestRecord(BaseModel):
    """Structured outcome record for a single executed test item."""

    __test__: ClassVar[bool] = False

    nodeid: str
    outcome: str
    duration_s: float = 0.0
    markers: list[str] = Field(default_factory=list)
    error_message: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RunSummary(BaseModel):
    """Aggregated test session execution summary."""

    profile: str = "default"
    total: int = 0
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    duration_s: float = 0.0
    pass_rate: float = 0.0
    records: list[TestRecord] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


@runtime_checkable
class AegisPlugin(Protocol):
    """Lifecycle hook protocol implemented by Aegis QA plugins."""

    name: str

    def on_session_start(self, cfg: AegisConfig) -> None:
        """Called once before tests start executing."""

    def on_test_result(self, record: TestRecord) -> None:
        """Called after each individual test item completes."""

    def on_session_end(self, summary: RunSummary) -> None:
        """Called once after all tests finish and summary is assembled."""
