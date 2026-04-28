"""Create the feedback SQLite file (empty schema) if missing.

DVC `ingest` depends on `data/feedback/ground_truth.db`; this script matches the
API `init_db()` schema so local/CI/Airflow can run `dvc repro` before any traffic.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
os.environ.setdefault("PROJECT_ROOT", str(_ROOT))

from src.backend.fastapi_app import init_db
from src.config import load_params, repo_root


def main() -> None:
    init_db()
    p = load_params()
    db = repo_root() / p["paths"]["feedback_db"]
    print(f"Feedback DB ready: {db}")


if __name__ == "__main__":
    main()
