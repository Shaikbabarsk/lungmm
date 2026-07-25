"""YAML config loading into nested attribute-accessible objects."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.utils.paths import project_root, resolve_path


class ConfigDict(dict):
    """Dict with attribute access for nested config trees."""

    def __getattr__(self, item: str) -> Any:
        try:
            return self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _to_config(obj: Any) -> Any:
    if isinstance(obj, dict):
        return ConfigDict({k: _to_config(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_config(v) for v in obj]
    return obj


def load_config(path: str | Path | None = None) -> ConfigDict:
    """Load YAML config; default is ``configs/default.yaml``."""
    cfg_path = resolve_path(path) if path else project_root() / "configs" / "default.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping: {cfg_path}")
    return _to_config(raw)
