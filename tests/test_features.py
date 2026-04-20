"""Feature pipeline tests (DVC stage logic)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_ingest_and_features(tiny_project: Path, monkeypatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    env = {**__import__("os").environ}
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PROJECT_ROOT"] = str(tiny_project)
    env["PARAMS_PATH"] = str(tiny_project / "params.yaml")
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "src/data/ingest.py")],
        cwd=REPO_ROOT,
        check=True,
        env=env,
    )
    interim = tiny_project / "data/interim/tickets.csv"
    assert interim.exists()

    subprocess.run(
        [sys.executable, str(REPO_ROOT / "src/features/build_features.py")],
        cwd=REPO_ROOT,
        check=True,
        env=env,
    )
    assert (tiny_project / "models/vectorizer/vectorizer.joblib").exists()
    assert (tiny_project / "data/processed/X_train.npz").exists()
