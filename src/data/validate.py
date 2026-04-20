"""Lightweight schema checks for interim / processed data."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import load_params, repo_root


def validate_interim(path: Path) -> None:
    df = pd.read_csv(path)
    required = {"text", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"interim must have columns {required}, got {list(df.columns)}") # Raise an error if the columns are missing
    if df["text"].isna().all():
        raise ValueError("all text values are null") # Raise an error if all the text values are null
    if len(df) < 10:
        raise ValueError(f"too few rows for training: {len(df)}") # Raise an error if there are less than 10 rows


def main() -> None:
    p = load_params()
    root = repo_root()
    validate_interim(root / p["paths"]["interim_csv"])
    print("interim OK")


if __name__ == "__main__":
    main()
