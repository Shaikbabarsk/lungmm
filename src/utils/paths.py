"""Project root and artifact path helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def project_root() -> Path:
    """Return repository root (parent of ``src/``)."""
    return Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path, root: Path | None = None) -> Path:
    """Resolve a path relative to the project root unless already absolute."""
    p = Path(path)
    if p.is_absolute():
        return p
    return (root or project_root()) / p


def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if missing; return absolute path."""
    p = resolve_path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def path_from_config(cfg: Any, key: str) -> Path:
    """Resolve ``cfg.paths.<key>`` against the project root."""
    rel = cfg.paths[key] if isinstance(cfg.paths, dict) else getattr(cfg.paths, key)
    return resolve_path(rel)
