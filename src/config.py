"""Load params.yaml and repo root."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

_ROOT = Path(__file__).resolve().parents[1]
_PARAMS: dict[str, Any] | None = None


def repo_root() -> Path:
    """Absolute path to repository root (parent of src/). Override with PROJECT_ROOT for tests."""
    env = os.environ.get("PROJECT_ROOT")
    if env:
        return Path(env).resolve()
    return _ROOT


def load_params() -> dict[str, Any]:
    """Load and cache params.yaml (override with PARAMS_PATH for tests)."""
    global _PARAMS
    if _PARAMS is not None:
        return _PARAMS
    path = os.environ.get("PARAMS_PATH", str(_ROOT / "params.yaml"))
    with open(path, encoding="utf-8") as f:
        _PARAMS = yaml.safe_load(f)
    return _PARAMS


def reset_params_cache() -> None:
    """Clear cached params (used in tests)."""
    global _PARAMS
    _PARAMS = None
