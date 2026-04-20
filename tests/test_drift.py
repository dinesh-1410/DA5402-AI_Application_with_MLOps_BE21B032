"""Drift / PSI helpers."""

from __future__ import annotations

from src.monitoring.drift import psi_categorical


def test_psi_categorical_identical() -> None:
    base = {"a": 0.5, "b": 0.5}
    actual = ["a", "b", "a", "b"]
    v = psi_categorical(base, actual)
    assert v >= 0.0
    assert v < 0.01
