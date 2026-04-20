"""Fit TF-IDF on train split. Save sparse matrices, vectorizer, drift baseline.

Interim `text` is built in ingest from **Product Purchased**, **Ticket Subject**,
and **Ticket Description**.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import load_params, repo_root
from src.features.drift_baseline import build_baseline_dict, save_baseline
from src.features.preprocess import clean_text


def main() -> None:
    p = load_params()
    root = repo_root()
    interim_path = root / p["paths"]["interim_csv"]
    proc_dir = root / p["paths"]["processed_dir"]
    proc_dir.mkdir(parents=True, exist_ok=True) 
    vec_path = root / p["paths"]["vectorizer_path"]
    vec_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_path = root / p["paths"]["baselines_path"] 

    df = pd.read_csv(interim_path)
    df["text"] = df["text"].map(clean_text) # Preprocess the text column
    df = df[df["text"].str.len() > 0] # Drop rows where the text is empty.

    X_raw = df["text"].tolist() # Convert the text column to a scikit-learn compatible format (list of strings).
    y = df["label"].astype(str).tolist() # Convert the label column to a scikit-learn compatible format (list of strings).

    split_cfg = p["split"]
    strat = y if split_cfg.get("stratify", True) else None # Stratify the data by the label column if the stratify flag is true.
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(  # Split the data into training and testing sets.
        X_raw,
        y,
        test_size=float(split_cfg["test_size"]), 
        random_state=int(split_cfg["random_state"]),
        stratify=strat,
    )

    tf_cfg = p["tfidf"]
    vectorizer = TfidfVectorizer( # Fit the TF-IDF vectorizer to the training data.
        max_features=int(tf_cfg["max_features"]), # Set the maximum number of features to use.
        ngram_range=(int(tf_cfg["ngram_min"]), int(tf_cfg["ngram_max"])), # Set the n-gram range to use.
        min_df=int(tf_cfg["min_df"]), # Set the minimum number of documents/rows to use.
        max_df=float(tf_cfg["max_df"]), # Set the maximum number of documents/rows to use.
        sublinear_tf=bool(tf_cfg.get("sublinear_tf", True)), # Set the sublinear_tf flag to use.
    )
    X_train = vectorizer.fit_transform(X_train_raw) # Fit the TF-IDF vectorizer to the training data.
    X_test = vectorizer.transform(X_test_raw) # Transform the testing data using the training data's TF-IDF vectorizer.

    sparse.save_npz(proc_dir / "X_train.npz", X_train) # Save the training data as a sparse matrix.
    sparse.save_npz(proc_dir / "X_test.npz", X_test) # Save the testing data as a sparse matrix.
    pd.Series(y_train, name="label").to_csv(proc_dir / "y_train.csv", index=False) # Save the training labels as a CSV file.
    pd.Series(y_test, name="label").to_csv(proc_dir / "y_test.csv", index=False) # Save the testing labels as a CSV file.

    joblib.dump(vectorizer, vec_path) # Save the TF-IDF vectorizer to a file.

    baseline = build_baseline_dict(X_train_raw, y_train) # Build the baseline dictionary.
    save_baseline(baseline, baseline_path) # Save the baseline dictionary to a file.

    print(
        f"Saved vectorizer, train/test matrices, baseline. Train: {X_train.shape[0]} Test: {X_test.shape[0]}"
    )


if __name__ == "__main__":
    main()
