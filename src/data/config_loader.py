"""Configuration loader for Customer 360 (Group 7)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


def get_project_root() -> Path:
    """Return the repository root directory containing configs/config.yaml."""
    current = Path(__file__).resolve()
    for parent in [current.parent, *current.parents]:
        if (parent / "configs" / "config.yaml").exists():
            return parent
    return Path.cwd().resolve()


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load YAML configuration from configs/config.yaml."""
    root = get_project_root()
    path = Path(config_path) if config_path else root / "configs" / "config.yaml"
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_project_root"] = str(root)
    return cfg


def resolve_path(cfg: Dict[str, Any], path_key: str) -> Path:
    """Resolve a relative path from cfg['paths'][path_key] against project root."""
    root = Path(cfg["_project_root"])
    rel = cfg["paths"][path_key]
    p = Path(rel)
    return p if p.is_absolute() else (root / p)
