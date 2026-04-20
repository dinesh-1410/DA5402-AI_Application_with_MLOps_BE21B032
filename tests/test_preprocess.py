"""Tests for text preprocessing."""

from __future__ import annotations

from src.features.preprocess import clean_text


def test_clean_text_lowercase_and_whitespace() -> None:
    assert clean_text("  Hello   WORLD  ") == "hello world"


def test_clean_text_empty() -> None:
    assert clean_text("") == ""
