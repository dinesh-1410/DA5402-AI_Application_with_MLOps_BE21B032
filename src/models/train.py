"""Train LogisticRegression on TF-IDF features; log MLflow; save clf.joblib."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import load_params, repo_root


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], # Get the current git commit hash.
            cwd=_ROOT, # Set the current working directory to the root of the repository.
            stderr=subprocess.DEVNULL, 
            text=True,
        )
        return out.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown" # Return "unknown" if the git commit hash is not found.


def _p95_ms(latencies_ms: list[float]) -> float: # Calculate the 95th percentile of the latencies.
    if not latencies_ms: 
        return 0.0
    return float(np.percentile(latencies_ms, 95)) 


def main() -> None:
    p = load_params() 
    root = repo_root()
    proc = root / p["paths"]["processed_dir"]
    vec_path = root / p["paths"]["vectorizer_path"]
    clf_path = root / p["paths"]["classifier_path"]
    clf_path.parent.mkdir(parents=True, exist_ok=True)

    X_train = sparse.load_npz(proc / "X_train.npz")
    y_train = pd.read_csv(proc / "y_train.csv")["label"].astype(str).tolist()

    mcfg = p["model"]
    clf = LogisticRegression( # Fit the logistic regression model to the training data.
        C=float(mcfg["C"]), # Set the regularization parameter.
        max_iter=int(mcfg["max_iter"]), # Set the maximum number of iterations.
        class_weight=mcfg.get("class_weight") or None, # Set the class weight 
        solver=str(mcfg["solver"]), # Set the solver to use (SAGA for large datasets & multiclass classification)
        n_jobs=-1, # Set the number of jobs to use.
    )
    clf.fit(X_train, y_train) # Fit the logistic regression model to the training data.

    train_pred = clf.predict(X_train) # Predict the labels of the training data.
    train_f1 = float(f1_score(y_train, train_pred, average="weighted")) # Calculate the F1 score of the training data.

    # Business proxy: batch latency on a slice of train (sparse dot + predict)
    latencies: list[float] = [] # List to store the latencies.
    n = min(200, X_train.shape[0]) # Set the number of samples to use (at most 200)
    rng = np.random.default_rng(p.get("rng", 42))
    idx = rng.choice(X_train.shape[0], size=n, replace=False) # Randomly sample 200 indices from the training data.
    for i in idx:
        t0 = time.perf_counter() # Start the timer.
        _ = clf.predict(X_train[i : i + 1]) # Predict the label of the i-th sample.
        latencies.append((time.perf_counter() - t0) * 1000.0) # Append the latency in milliseconds to the list.
    p95 = _p95_ms(latencies) # Calculate the 95th percentile of the latencies.

    joblib.dump(clf, clf_path) # Save the logistic regression model to a file.

    mlruns_dir = root / "mlruns" # Set the mlruns directory.
    mlruns_dir.mkdir(parents=True, exist_ok=True) # Create the mlruns directory if it doesn't exist.
    default_uri = mlruns_dir.as_uri() # Get the URI of the mlruns directory.
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", default_uri) # Get the tracking URI from the environment variables or use the default URI.
    mlflow.set_tracking_uri(tracking_uri) # Set the tracking URI.
    mlflow.set_experiment(p["mlflow"]["experiment_name"]) # Set the experiment name.

    commit = _git_commit() # Get the git commit hash.
    with mlflow.start_run(run_name="train"): # Start a new MLflow run.
        mlflow.set_tag("git_commit", commit) # Set the git commit hash as a tag.
        mlflow.set_tag("dvc_stage", "train") # Set the DVC stage as a tag.
        mlflow.log_params(
            {
                "C": mcfg["C"], # Set the regularization parameter.
                "max_iter": mcfg["max_iter"], # Set the maximum number of iterations.
                "solver": mcfg["solver"], # Set the solver to use.
                "class_weight": str(mcfg.get("class_weight")), # Set the class weight.
            }
        )
        mlflow.log_metric("weighted_f1_train", train_f1) # Log the F1 score of the training data.
        mlflow.log_metric("p95_latency_ms_batch", p95) # Log the 95th percentile of the latencies.
        mlflow.log_artifact(str(vec_path), artifact_path="deps") # Log the vectorizer as an artifact.
        mlflow.sklearn.log_model(clf, artifact_path="model") # Log the logistic regression model as an artifact.

    print(f"Saved classifier to {clf_path}. train weighted_f1={train_f1:.4f} p95_ms~{p95:.2f}") # Print the F1 score and 95th percentile of the latencies.


if __name__ == "__main__":
    main()
