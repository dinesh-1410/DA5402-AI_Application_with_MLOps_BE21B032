"""Compute simple statistical baselines for drift monitoring (EDA / features stage)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.features.preprocess import clean_text 


def char_lengths(texts: list[str]) -> np.ndarray:
    cleaned = [clean_text(t) for t in texts] # Preprocess the text column
    return np.array([len(t) for t in cleaned], dtype=np.float64) # Return the array of character lengths of each row in the text column.


def label_proportions(labels: list[str]) -> dict[str, float]:
    s = pd.Series(labels, dtype=str)
    vc = s.value_counts(normalize=True) # Count the number of occurrences of each label and normalize the counts to get the distribution of each label.
    return {str(k): float(v) for k, v in vc.items()} 


def build_baseline_dict(texts: list[str], labels: list[str]) -> dict[str, Any]:
    lens = char_lengths(texts)
    return {
        "text_char_len": {
            "mean": float(np.mean(lens)),
            "std": float(np.std(lens)),
            "p50": float(np.percentile(lens, 50)), # Calculate the 50th percentile of the character lengths.
            "p95": float(np.percentile(lens, 95)), # Calculate the 95th percentile of the character lengths.
        },
        "label_dist": label_proportions(labels), 
        "n_samples": int(len(texts)),
    }


def save_baseline(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def main() -> None:
    """CLI: recompute baseline from interim CSV into models/baselines (optional utility)."""
    from src.config import load_params, repo_root

    p = load_params()
    root = repo_root()
    interim = root / p["paths"]["interim_csv"]
    out = root / p["paths"]["baselines_path"]
    df = pd.read_csv(interim)
    data = build_baseline_dict(df["text"].tolist(), df["label"].tolist())
    save_baseline(data, out) 
    print(f"Wrote baseline to {out}") 


if __name__ == "__main__":
    main()
