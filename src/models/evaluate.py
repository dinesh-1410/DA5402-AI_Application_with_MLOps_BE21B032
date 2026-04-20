"""Evaluate on hold-out; write metrics.json + confusion matrix; MLflow + optional registry."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from scipy import sparse
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import load_params, repo_root


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def main() -> None:
    p = load_params()
    root = repo_root()
    proc = root / p["paths"]["processed_dir"]
    clf_path = root / p["paths"]["classifier_path"]
    metrics_path = root / p["paths"]["metrics_path"]
    cm_path = root / p["paths"]["confusion_matrix_path"]
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    clf = joblib.load(clf_path) # Load the logistic regression model from a file.
    X_test = sparse.load_npz(proc / "X_test.npz") # Load the testing data as a sparse matrix.
    y_test = pd.read_csv(proc / "y_test.csv")["label"].astype(str).tolist() # Load the testing labels as a list of strings.

    y_pred = clf.predict(X_test) # Predict the labels of the testing data.
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted")) # Calculate the F1 score of the testing data.
    report = classification_report(y_test, y_pred, output_dict=True) # Generate a classification report.

    metrics = {
        "weighted_f1": weighted_f1, 
        "classification_report": report,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    fig, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, xticks_rotation=45)
    fig.tight_layout()
    fig.savefig(cm_path)
    plt.close(fig)

    mlruns_dir = root / "mlruns" 
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    default_uri = mlruns_dir.as_uri()
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", default_uri) 
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(p["mlflow"]["experiment_name"])
    commit = _git_commit()

    name = p["mlflow"]["registered_model_name"]
    with mlflow.start_run(run_name="evaluate") as run:
        mlflow.set_tag("git_commit", commit)
        mlflow.set_tag("dvc_stage", "evaluate")
        mlflow.log_metric("weighted_f1_test", weighted_f1)
        mlflow.log_artifact(str(metrics_path), artifact_path="metrics")
        mlflow.log_artifact(str(cm_path), artifact_path="plots")

        if weighted_f1 >= 0.85: # If the F1 score is greater than or equal to 0.85, register the model.
            mlflow.sklearn.log_model(clf, artifact_path="model")
            run_id = run.info.run_id # Get the run ID.
            try:
                mlflow.register_model(f"runs:/{run_id}/model", name) # Register the model.
                print(f"Registered model {name} from evaluate run {run_id} (same run as metrics + model artifact).")
            except Exception as e:
                print(f"Registry note: {e}") 

    print(f"weighted_f1_test={weighted_f1:.4f} metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
