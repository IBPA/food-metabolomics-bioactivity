"""Small configuration helpers used by the manuscript scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_yaml(path: str | Path | None) -> dict[str, Any]:
    """Load a YAML config file if provided; return an empty dict otherwise."""
    if path is None:
        return {}
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - import guard
        raise RuntimeError("Install pyyaml to use YAML config files.") from exc

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected mapping at top level of {config_path}")
    return loaded


def resolve_path(path: str | Path | None, base: str | Path | None = None) -> Path | None:
    if path in (None, ""):
        return None
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return (Path(base) if base else repo_root()) / p


def deep_get(mapping: Mapping[str, Any], dotted_key: str, default: Any = None) -> Any:
    value: Any = mapping
    for part in dotted_key.split("."):
        if not isinstance(value, Mapping) or part not in value:
            return default
        value = value[part]
    return value


def ensure_parent(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
