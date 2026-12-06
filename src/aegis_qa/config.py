"""Pydantic v2 configuration models and layered YAML + environment loader."""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class SutConfig(BaseModel):
    """Target System Under Test (SUT) connection and health settings."""

    host: str = "127.0.0.1"
    port: int = 18080
    startup_timeout_seconds: float = 15.0
    health_endpoint: str = "/healthz"


class ExecutionConfig(BaseModel):
    """Test runner execution and browser settings."""

    workers: str = "auto"
    timeout_seconds: float = 60.0
    browser: str = "chromium"
    headless: bool = True
    log_level: str = "INFO"


class RetryConfig(BaseModel):
    """Retry and exponential backoff defaults."""

    max_attempts: int = 3
    base_delay_seconds: float = 0.25
    max_delay_seconds: float = 2.0
    jitter: bool = True


class MobileConfig(BaseModel):
    """Appium / W3C mobile automation settings."""

    mode: str = "w3c_harness"
    platform: str = "android"
    appium_server_url: str = "http://127.0.0.1:4723"
    implicit_wait_seconds: float = 5.0
    command_timeout_seconds: float = 30.0


class LlmConfig(BaseModel):
    """Dual-mode LLM evaluation and AI safety threshold settings."""

    mode: str = "local"
    model_name: str = "aegis-deterministic-judge-v1"
    groundedness_threshold: float = 0.70
    faithfulness_threshold: float = 0.75
    relevancy_threshold: float = 0.70
    langsmith_project: str = "aegis-qa-platform"


class ReportingConfig(BaseModel):
    """Report and artifact output locations."""

    artifacts_dir: str = "artifacts"
    allure_results_dir: str = "artifacts/allure-results"
    html_report_path: str = "artifacts/report.html"
    json_summary_path: str = "artifacts/summary.json"


class AegisConfig(BaseModel):
    """Top-level Aegis QA Platform configuration."""

    profile: str = "default"
    sut: SutConfig = Field(default_factory=SutConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    retry: RetryConfig = Field(default_factory=RetryConfig)
    mobile: MobileConfig = Field(default_factory=MobileConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    reporting: ReportingConfig = Field(default_factory=ReportingConfig)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` into a copy of `base`."""
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML mapping file safely."""
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


def _resolve_config_dir(config_dir: Path | None) -> Path:
    """Resolve the configuration directory from explicit path, CWD, or package root."""
    if config_dir is not None:
        return config_dir
    cwd_config = Path.cwd() / "config"
    if cwd_config.is_dir():
        return cwd_config
    return Path(__file__).resolve().parents[2] / "config"


def _apply_env_overrides(merged: dict[str, Any]) -> dict[str, Any]:
    """Apply AEGIS_* environment variable overrides onto a merged config dict."""
    if llm_mode := os.environ.get("AEGIS_LLM_MODE", "").strip():
        merged.setdefault("llm", {})["mode"] = llm_mode
    if mobile_mode := os.environ.get("AEGIS_MOBILE_MODE", "").strip():
        merged.setdefault("mobile", {})["mode"] = mobile_mode
    if sut_port := os.environ.get("AEGIS_SUT_PORT", "").strip():
        merged.setdefault("sut", {})["port"] = int(sut_port)
    if workers := os.environ.get("AEGIS_WORKERS", "").strip():
        merged.setdefault("execution", {})["workers"] = workers
    return merged


def load_config(profile: str | None = None, config_dir: Path | None = None) -> AegisConfig:
    """Load layered configuration: default.yaml + <profile>.yaml + AEGIS_* env overrides."""
    resolved_dir = _resolve_config_dir(config_dir)
    effective_profile = (profile or os.environ.get("AEGIS_PROFILE", "").strip() or "default")

    merged = _read_yaml(resolved_dir / "default.yaml")
    if effective_profile != "default":
        profile_data = _read_yaml(resolved_dir / f"{effective_profile}.yaml")
        merged = _deep_merge(merged, profile_data)

    merged["profile"] = effective_profile
    merged = _apply_env_overrides(merged)
    return AegisConfig.model_validate(merged)
