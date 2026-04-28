"""Download Bitext Customer Support dataset and write `data/raw/tickets.csv`.

Source: https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset

Column mapping:
  - Ticket ID            -> row index
  - Product Purchased    -> ""  (kept for schema compatibility; UI collects it
                             live and stores it with request_id, but it is NOT
                             used as a model feature)
  - Ticket Subject       -> ""  (kept for schema compatibility; unused)
  - Ticket Description   -> bitext.instruction (the user's message — the ONLY
                             text the classifier sees)
  - Ticket Type          -> bitext.category (coarse 11-class CRM routing label)

Usage:
  py -3.12 scripts/fetch_bitext.py
  py -3.12 scripts/fetch_bitext.py --label intent   # finer-grained labels
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def _load_bitext() -> pd.DataFrame:
    """Prefer `datasets` (robust). Fallback to direct CSV from HF hub."""
    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset(
            "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
            split="train",
        )
        return ds.to_pandas()
    except Exception as exc:  # pragma: no cover - runtime fallback
        print(f"[fetch] `datasets` path failed ({exc}); trying raw CSV via pandas…")
        url = (
            "https://huggingface.co/datasets/"
            "bitext/Bitext-customer-support-llm-chatbot-training-dataset/"
            "resolve/main/bitext-customer-support-llm-chatbot-training-dataset.csv"
        )
        return pd.read_csv(url)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default="data/raw/tickets.csv",
        help="Output CSV path (default: data/raw/tickets.csv)",
    )
    parser.add_argument(
        "--label",
        default="category",
        choices=["category", "intent"],
        help="Which Bitext column to use as the label.",
    )
    parser.add_argument(
        "--per-class",
        type=int,
        default=0,
        help="If >0, cap rows per class (useful for faster smoke tests).",
    )
    args = parser.parse_args()

    df = _load_bitext()
    print(f"[fetch] Loaded Bitext: {len(df)} rows, columns={list(df.columns)}")

    required = {"instruction", args.label}
    missing = required.difference(df.columns)
    if missing:
        raise SystemExit(f"Bitext dataset missing expected columns: {missing}")

    df = df.rename(columns={"instruction": "_text", args.label: "_label"})
    df = df[df["_text"].astype(str).str.strip().str.len() > 0]
    df = df[df["_label"].astype(str).str.strip().str.len() > 0]

    if args.per_class and args.per_class > 0:
        df = (
            df.groupby("_label", group_keys=False)
            .apply(lambda g: g.sample(min(len(g), args.per_class), random_state=42))
            .reset_index(drop=True)
        )

    out = pd.DataFrame(
        {
            "Ticket ID": range(1, len(df) + 1),
            "Product Purchased": "",
            "Ticket Subject": "",
            "Ticket Description": df["_text"].astype(str).values,
            "Ticket Type": df["_label"].astype(str).values,
        }
    )

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    print(f"[fetch] Wrote {len(out)} rows to {out_path}")
    print("[fetch] Class distribution:")
    print(out["Ticket Type"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
