"""YAML configuration loading with dot-path CLI override support."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file into a Python dictionary."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Config file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of {file_path}, got {type(data).__name__}")
    return data


def _coerce_value(raw: str) -> Any:
    """Coerce a CLI override string using YAML scalar parsing (plus YAML 1.2 scientific floats)."""
    parsed = yaml.safe_load(raw)
    if isinstance(parsed, str):
        try:
            # PyYAML (YAML 1.1) treats '5e-5' (without decimal point) as a string
            if any(c in raw for c in ("e", "E")) and not raw.startswith(("'", '"')):
                return float(raw)
        except ValueError:
            pass
    return parsed


def apply_overrides(config: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply dot-separated key=value overrides to a nested config dict in place."""
    if not overrides:
        return config
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be in 'key.subkey=value' format, got: {item!r}")
        key_path, raw_val = item.split("=", 1)
        parts = [p.strip() for p in key_path.split(".") if p.strip()]
        if not parts:
            raise ValueError(f"Invalid override key path: {key_path!r}")
        cursor = config
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = _coerce_value(raw_val)
    return config


def resolve_datasets_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load configs/datasets.yaml relative to project root or explicit path."""
    if config_path is not None:
        return load_yaml(config_path)
    # Search upward from this module to find configs/datasets.yaml
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        candidate = parent / "configs" / "datasets.yaml"
        if candidate.exists():
            return load_yaml(candidate)
    cwd_candidate = Path.cwd() / "configs" / "datasets.yaml"
    if cwd_candidate.exists():
        return load_yaml(cwd_candidate)
    raise FileNotFoundError("Could not locate configs/datasets.yaml")
