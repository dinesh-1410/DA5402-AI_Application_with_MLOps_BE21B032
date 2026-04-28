"""FastAPI endpoint tests."""

from __future__ import annotations

import yaml
import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.backend import fastapi_app as fa
from src.config import reset_params_cache


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    reset_params_cache()
    key = Fernet.generate_key().decode()
    monkeypatch.setenv("FERNET_KEY", key)
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))

    cfg = {
        "paths": {
            "feedback_db": str(tmp_path / "fb.db"),
            "retrain_flag": str(tmp_path / "retrain.flag"),
            "baselines_path": str(tmp_path / "baseline.json"),
        },
        "monitoring": {
            "error_rate_threshold": 0.05,
            "psi_threshold": 0.25,
            "min_feedback_pairs_for_monitoring": 1,
        },
        "data": {},
        "split": {},
        "tfidf": {},
        "model": {},
        "mlflow": {},
    }
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setenv("PARAMS_PATH", str(tmp_path / "params.yaml"))
    (tmp_path / "baseline.json").write_text(
        '{"text_char_len": {"mean": 20, "std": 5, "p50": 20, "p95": 40}, '
        '"label_dist": {"Billing": 0.5, "Technical": 0.5}, "n_samples": 100}',
        encoding="utf-8",
    )
    reset_params_cache()

    texts = [
        "billing issue refund",
        "technical bug crash",
        "billing wrong charge",
        "technical login",
    ]
    labels = ["Billing", "Technical", "Billing", "Technical"]
    v = TfidfVectorizer()
    X = v.fit_transform(texts)
    clf = LogisticRegression(solver="liblinear")
    clf.fit(X, labels)

    with TestClient(fa.app) as client:
        fa._vectorizer = v
        fa._clf = clf
        yield client

    reset_params_cache()
    fa._vectorizer = None
    fa._clf = None


def test_health(api_client: TestClient) -> None:
    r = api_client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_ready(api_client: TestClient) -> None:
    r = api_client.get("/ready")
    assert r.status_code == 200


def test_predict_and_feedback(api_client: TestClient) -> None:
    r = api_client.post("/predict", json={"text": "refund not processed"})
    assert r.status_code == 200
    body = r.json()
    rid = body["request_id"]
    fb = api_client.post(
        "/feedback",
        json={"request_id": rid, "true_label": body["label"], "ticket_text": "refund not processed"},
    )
    assert fb.status_code == 200
    assert fb.json()["status"] == "ok"


def test_error_rate_is_known_wrong_over_all_predictions(api_client: TestClient) -> None:
    """Numerator is mismatched feedback rows; denominator is every stored prediction row."""
    r1 = api_client.post("/predict", json={"text": "billing issue refund"})
    r2 = api_client.post("/predict", json={"text": "technical bug crash"})
    assert r1.status_code == 200 and r2.status_code == 200
    b1, b2 = r1.json(), r2.json()
    fb = api_client.post(
        "/feedback",
        json={
            "request_id": b1["request_id"],
            "true_label": "DefinitelyNotThePrediction",
            "ticket_text": "billing issue refund",
        },
    )
    assert fb.status_code == 200
    out = fb.json()
    assert out["error_rate"] is not None
    assert out["feedback_pairs"] == 1
    assert out["error_rate"] == pytest.approx(0.5)


def test_metrics_endpoint(api_client: TestClient) -> None:
    r = api_client.get("/metrics")
    assert r.status_code == 200
    assert b"ticket_predictions_total" in r.content
