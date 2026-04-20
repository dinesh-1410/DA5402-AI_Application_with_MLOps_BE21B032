"""Raw CSV -> interim CSV (normalized text + label columns).

Kaggle suraj520 customer-support-ticket-dataset mapping:
  y (target):  Ticket Type  (ground truth label)
  X (text for TF-IDF):  Product Purchased, Ticket Subject, Ticket Description
    — concatenated in that order with spaces so TF-IDF sees full semantic context.

Data refresh:
  On each run we also pull human-verified rows from the feedback SQLite DB
  (predictions JOIN feedback) and append them to the interim output. This makes
  retraining adapt to drift rather than replay only the static base dataset.
  Feedback rows without a stored ticket_enc or without FERNET_KEY are skipped.
"""

from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import load_params, repo_root

TARGET_LABEL_COL = "Ticket Type"
CANONICAL_TEXT_COLUMNS = (
    "Product Purchased",
    "Ticket Subject",
    "Ticket Description",
)


def _load_feedback_rows(db_path: Path) -> pd.DataFrame:
    """Return DataFrame(text, label, source_id) from SQLite predictions+feedback.

    Requires FERNET_KEY to decrypt ticket_enc; rows without ciphertext are skipped.
    """
    if not db_path.exists():
        return pd.DataFrame(columns=["text", "label", "source_id"])
    key = os.environ.get("FERNET_KEY")
    try:
        conn = sqlite3.connect(str(db_path))
        try:
            rows = conn.execute(
                """
                SELECT f.request_id, f.true_label, p.ticket_enc
                FROM feedback f
                JOIN predictions p ON p.request_id = f.request_id
                WHERE f.true_label IS NOT NULL AND LENGTH(f.true_label) > 0
                """
            ).fetchall()
        finally:
            conn.close()
    except sqlite3.DatabaseError:
        return pd.DataFrame(columns=["text", "label", "source_id"])

    if not rows:
        return pd.DataFrame(columns=["text", "label", "source_id"])

    if not key:
        print(
            f"[ingest] Found {len(rows)} feedback rows but FERNET_KEY is not set; skipping merge."
        )
        return pd.DataFrame(columns=["text", "label", "source_id"])

    from src.security import decrypt_text

    texts: list[str] = []
    labels: list[str] = []
    ids: list[str] = []
    skipped = 0
    for rid, true_label, enc in rows:
        if not enc:
            skipped += 1
            continue
        try:
            t = decrypt_text(enc, key)
        except Exception:
            skipped += 1
            continue
        t = (t or "").strip()
        if not t:
            skipped += 1
            continue
        texts.append(t)
        labels.append(str(true_label))
        ids.append(f"feedback:{rid}")

    if skipped:
        print(f"[ingest] Skipped {skipped} feedback rows (no ciphertext or decrypt failed).")
    return pd.DataFrame({"text": texts, "label": labels, "source_id": ids})


def main() -> None:
    p = load_params()
    root = repo_root()
    raw_path = root / p["paths"]["raw_csv"]
    out_path = root / p["paths"]["interim_csv"]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data_cfg = p["data"]
    text_cols = data_cfg["text_columns"]
    label_col = data_cfg["label_column"]
    id_col = data_cfg.get("id_column")

    if list(text_cols) != list(CANONICAL_TEXT_COLUMNS):
        raise ValueError(
            "Feature map contract: data.text_columns must be exactly "
            f"{list(CANONICAL_TEXT_COLUMNS)!r} (in that order); got {text_cols!r}. "
            "See docs/data_provenance.md."
        )
    if label_col != TARGET_LABEL_COL:
        raise ValueError(
            "Feature map contract: data.label_column must be "
            f"{TARGET_LABEL_COL!r}; got {label_col!r}. See docs/data_provenance.md."
        )

    df = pd.read_csv(raw_path)

    missing = [c for c in list(CANONICAL_TEXT_COLUMNS) + [TARGET_LABEL_COL] if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns for ingest: {missing}. Columns present: {list(df.columns)}"
        )

    def combine_feature_text(row: pd.Series) -> str:
        parts: list[str] = []
        for c in text_cols:
            v = row.get(c)
            if pd.notna(v) and str(v).strip():
                parts.append(str(v).strip())
        return " ".join(parts)

    df["_text"] = df.apply(combine_feature_text, axis=1)
    df = df[df["_text"].str.len() > 0]
    df = df[df[label_col].notna() & (df[label_col].astype(str).str.len() > 0)]

    base = pd.DataFrame(
        {
            "text": df["_text"].values,
            "label": df[label_col].astype(str).values,
        }
    )
    if id_col and id_col in df.columns:
        base["source_id"] = df[id_col].astype(str).values
    else:
        base["source_id"] = [f"raw:{i}" for i in range(len(base))]

    fb_db = root / p["paths"]["feedback_db"]
    feedback_df = _load_feedback_rows(fb_db)

    merged = pd.concat([base, feedback_df], ignore_index=True)
    before = len(merged)
    merged = merged.drop_duplicates(subset=["text", "label"], keep="last").reset_index(drop=True)
    after = len(merged)

    merged.to_csv(out_path, index=False)
    print(
        f"[ingest] Wrote {after} rows to {out_path} "
        f"(base={len(base)}, feedback={len(feedback_df)}, dropped_dupes={before - after})"
    )


if __name__ == "__main__":
    main()
