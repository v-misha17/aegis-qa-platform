"""Plugin system exports for Aegis QA Platform."""

from aegis_qa.plugins.base import AegisPlugin, RunSummary, TestRecord
from aegis_qa.plugins.registry import PluginRegistry, build_default_registry

__all__ = [
    "AegisPlugin",
    "PluginRegistry",
    "RunSummary",
    "TestRecord",
    "build_default_registry",
]
