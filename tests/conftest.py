"""Shared pytest helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.config import reset_params_cache


def write_minimal_params(root: Path) -> None:
    """Write params.yaml under root with all paths inside root."""
    cfg = {
        "paths": {
            "raw_csv": str(root / "data/raw/tickets.csv"),
            "interim_csv": str(root / "data/interim/tickets.csv"),
            "processed_dir": str(root / "data/processed"),
            "vectorizer_path": str(root / "models/vectorizer/vectorizer.joblib"),
            "classifier_path": str(root / "models/classifier/clf.joblib"),
            "baselines_path": str(root / "models/baselines/feature_stats.json"),
            "metrics_path": str(root / "models/metrics.json"),
            "confusion_matrix_path": str(root / "models/confusion_matrix.png"),
            "feedback_db": str(root / "data/feedback/test.db"),
            "retrain_flag": str(root / "triggers/retrain.flag"),
        },
        "data": {
            "dataset_slug": "dummy",
            "raw_filename": "tickets.csv",
            "text_columns": ["Ticket Description"],
            "label_column": "Ticket Type",
            "id_column": "Ticket ID",
        },
        "split": {"test_size": 0.3, "random_state": 42, "stratify": True},
        "tfidf": {
            "max_features": 100,
            "ngram_min": 1,
            "ngram_max": 2,
            "min_df": 1,
            "max_df": 1.0,
            "sublinear_tf": True,
        },
        "model": {
            "name": "logistic_regression",
            "C": 1.0,
            "max_iter": 500,
            "class_weight": "balanced",
            "solver": "liblinear",
        },
        "monitoring": {
            "error_rate_threshold": 0.05,
            "psi_threshold": 0.25,
            "min_feedback_pairs_for_monitoring": 1,
        },
        "mlflow": {"experiment_name": "test-exp", "registered_model_name": "test-model"},
    }
    (root / "params.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")


def write_sample_raw_csv(path: Path, n: int = 24) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    types = ["Billing", "Technical", "General", "Refund"]
    products = ["P1", "P2", "P3"]
    rows = []
    for i in range(n):
        t = types[i % len(types)]
        rows.append(
            {
                "Ticket ID": i + 1,
                "Product Purchased": products[i % len(products)],
                "Ticket Subject": f"subject {i} {t}",
                "Ticket Description": f"details {i} for {t}",
                "Ticket Type": t,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


@pytest.fixture
def tiny_project(tmp_path, monkeypatch) -> Path:
    """Isolated project directory with params + raw CSV."""
    reset_params_cache()
    write_minimal_params(tmp_path)
    monkeypatch.setenv("PARAMS_PATH", str(tmp_path / "params.yaml"))
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", str(tmp_path / "mlruns"))
    (tmp_path / "data/raw").mkdir(parents=True)
    (tmp_path / "data/interim").mkdir(parents=True)
    (tmp_path / "data/processed").mkdir(parents=True)
    (tmp_path / "models/vectorizer").mkdir(parents=True)
    (tmp_path / "models/classifier").mkdir(parents=True)
    (tmp_path / "models/baselines").mkdir(parents=True)
    (tmp_path / "data/feedback").mkdir(parents=True)
    (tmp_path / "triggers").mkdir(parents=True)
    write_sample_raw_csv(tmp_path / "data/raw/tickets.csv")
    reset_params_cache()
    yield tmp_path
    reset_params_cache()
