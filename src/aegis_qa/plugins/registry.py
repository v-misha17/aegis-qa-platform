"""Plugin registry for registering and dispatching lifecycle hooks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aegis_qa.config import AegisConfig
from aegis_qa.plugins.base import AegisPlugin


class PluginRegistry:
    """Manages registered Aegis plugins and broadcasts lifecycle hooks."""

    def __init__(self) -> None:
        self._plugins: dict[str, AegisPlugin] = {}

    def register(self, plugin: AegisPlugin) -> None:
        """Register a plugin instance by its unique name."""
        if not isinstance(plugin, AegisPlugin):
            raise TypeError(f"Plugin {plugin!r} does not satisfy AegisPlugin protocol.")
        if not plugin.name or not plugin.name.strip():
            raise ValueError("Plugin name must be a non-empty string.")
        if plugin.name in self._plugins:
            raise ValueError(f"Plugin '{plugin.name}' is already registered.")
        self._plugins[plugin.name] = plugin

    def list_plugins(self) -> list[str]:
        """Return registered plugin names in registration order."""
        return list(self._plugins.keys())

    def emit(self, hook: str, *args: Any, **kwargs: Any) -> None:
        """Invoke a named lifecycle hook on all registered plugins."""
        for plugin in self._plugins.values():
            handler = getattr(plugin, hook, None)
            if handler is None or not callable(handler):
                raise AttributeError(f"Plugin '{plugin.name}' does not implement hook '{hook}'.")
            handler(*args, **kwargs)


def build_default_registry(cfg: AegisConfig) -> PluginRegistry:
    """Create a PluginRegistry populated with the default Aegis lifecycle plugins."""
    from aegis_qa.engine.reporting import JsonSummaryPlugin

    registry = PluginRegistry()
    registry.register(JsonSummaryPlugin(output_path=Path(cfg.reporting.json_summary_path)))
    return registry
