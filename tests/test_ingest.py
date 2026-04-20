"""Ingest: Ticket Type = y; Product Purchased + Ticket Subject + Ticket Description = X text."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_ingest_concatenates_three_fields_for_x(tmp_path, monkeypatch) -> None:
    from tests.conftest import write_minimal_params

    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("PARAMS_PATH", str(tmp_path / "params.yaml"))
    write_minimal_params(tmp_path)
    (tmp_path / "data/raw").mkdir(parents=True)
    raw = tmp_path / "data/raw/tickets.csv"
    rows = []
    for i in range(12):
        rows.append(
            {
                "Ticket ID": i,
                "Product Purchased": f"PROD{i}",
                "Ticket Subject": f"SUBJ{i}",
                "Ticket Description": f"DESC{i}",
                "Ticket Type": "TypeA" if i % 2 == 0 else "TypeB",
            }
        )
    pd.DataFrame(rows).to_csv(raw, index=False)

    env = {**__import__("os").environ}
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PROJECT_ROOT"] = str(tmp_path)
    env["PARAMS_PATH"] = str(tmp_path / "params.yaml")
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "src/data/ingest.py")],
        cwd=REPO_ROOT,
        check=True,
        env=env,
    )

    interim = pd.read_csv(tmp_path / "data/interim/tickets.csv")
    first = interim.iloc[0]["text"]
    assert "PROD0" in first and "SUBJ0" in first and "DESC0" in first
    assert set(interim["label"].unique()) <= {"TypeA", "TypeB"}


def test_ingest_rejects_wrong_label_param(tmp_path, monkeypatch) -> None:
    from src.config import reset_params_cache
    from tests.conftest import write_minimal_params

    reset_params_cache()
    write_minimal_params(tmp_path)
    import yaml

    p = yaml.safe_load((tmp_path / "params.yaml").read_text(encoding="utf-8"))
    p["data"]["label_column"] = "Ticket Subject"
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(p), encoding="utf-8")
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("PARAMS_PATH", str(tmp_path / "params.yaml"))
    (tmp_path / "data/raw").mkdir(parents=True)
    pd.DataFrame(
        {
            "Product Purchased": ["x"],
            "Ticket Subject": ["s"],
            "Ticket Description": ["d"],
            "Ticket Type": ["t"],
        }
    ).to_csv(tmp_path / "data/raw/tickets.csv", index=False)

    env = {**__import__("os").environ}
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PROJECT_ROOT"] = str(tmp_path)
    env["PARAMS_PATH"] = str(tmp_path / "params.yaml")
    r = subprocess.run(
        [sys.executable, str(REPO_ROOT / "src/data/ingest.py")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=env,
    )
    reset_params_cache()
    assert r.returncode != 0
    assert "Feature map contract" in (r.stderr + r.stdout)
