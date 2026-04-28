"""FastAPI inference API: /health, /ready, /predict, /feedback, /metrics."""

from __future__ import annotations

import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import httpx
import joblib
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.backend.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    ReadyResponse,
)
from src.config import load_params, repo_root
from src.features.preprocess import clean_text
from src.logger import get_logger
from src.monitoring import drift as drift_lib
from src.monitoring.metrics import (
    DRIFT_PSI,
    ERROR_RATE_ROLLING,
    FEEDBACK_TOTAL,
    PREDICTIONS_TOTAL,
    PREDICT_LATENCY_SECONDS,
)
from src.security import encrypt_text

log = get_logger(__name__) # Get the logger for the current module (fastapi_app.py)

app = FastAPI(title="Ticket Classifier API", version="1.0.0")

_vectorizer = None
_clf = None
_model_version = os.environ.get("MODEL_VERSION", "local")


def _db_path() -> Path:
    p = load_params()
    return repo_root() / p["paths"]["feedback_db"] # Return the path to the feedback database


def _retrain_flag_path() -> Path:
    p = load_params()
    return repo_root() / p["paths"]["retrain_flag"] # Return the path to the retrain flag


@contextmanager # Context manager to manage the database connection
def db_conn(): 
    path = _db_path() # Get the path to the feedback database
    path.parent.mkdir(parents=True, exist_ok=True) # Create the parent directory if it doesn't exist
    conn = sqlite3.connect(str(path)) # Connect to the database
    try:
        yield conn # Yield the connection to the database 
        conn.commit() # Commit the transaction
    finally:
        conn.close() # Close the connection


def init_db() -> None:
    with db_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                request_id TEXT PRIMARY KEY,
                pred_label TEXT NOT NULL,
                ticket_enc BLOB,
                product_purchased TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (
                request_id TEXT PRIMARY KEY,
                true_label TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        cols = {row[1] for row in conn.execute("PRAGMA table_info(predictions)").fetchall()}
        if "product_purchased" not in cols:
            conn.execute("ALTER TABLE predictions ADD COLUMN product_purchased TEXT")


def load_models() -> None:
    global _vectorizer, _clf
    p = load_params()
    root = repo_root()
    vpath = root / p["paths"]["vectorizer_path"]
    cpath = root / p["paths"]["classifier_path"]
    _vectorizer = joblib.load(vpath)
    _clf = joblib.load(cpath)
    log.info("Loaded vectorizer and classifier") 


@app.on_event("startup") # Startup event to initialize the database and load the models
def startup() -> None:
    init_db()
    try:
        load_models()
    except Exception as e:
        log.warning("Models not loaded at startup: %s", e)
    try:
        _sync_monitoring_gauges_from_db()
    except Exception as e:
        log.warning("Monitoring gauge sync at startup skipped: %s", e)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse: # Health endpoint to check if the API is running
    return HealthResponse(status="ok")


@app.get("/ready", response_model=ReadyResponse)
def ready() -> Response: # Ready endpoint to check if the models are loaded
    if _vectorizer is None or _clf is None:
        body = ReadyResponse(status="not_ready", detail="model artifacts missing")
        return Response(
            content=body.model_dump_json(), # Convert the body to a JSON string
            status_code=503, # Return a 503 (Service Unavailable) status code
            media_type="application/json", # Return a JSON response
        )
    return Response(
        content=ReadyResponse(status="ready").model_dump_json(), 
        status_code=200, # Return a 200 (OK) status code
        media_type="application/json",
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    if _vectorizer is None or _clf is None:
        raise HTTPException(status_code=503, detail="model not loaded") # Return a 503 (Service Unavailable) status code 
    t0 = time.perf_counter() # Get the current time
    text = clean_text(req.text) # Clean the text
    if not text:
        raise HTTPException(status_code=400, detail="empty text after cleaning") # Return a 400 (Bad Request) status code for empty text after cleaning
    X = _vectorizer.transform([text]) # Transform the text into a TFIDF vector
    proba = _clf.predict_proba(X)[0] # Predict the probability of the text
    pred = _clf.classes_[int(proba.argmax())] # Get the predicted class
    conf = float(proba.max()) # Get the confidence of the prediction
    rid = str(uuid.uuid4()) # Generate a random request ID (UUID)

    key = os.environ.get("FERNET_KEY") # Get the FERNET_KEY from the environment variables
    blob = None # Initialize the blob to None
    if key:
        blob = encrypt_text(req.text, key) # Encrypt the text

    product = (req.product_purchased or "").strip() or None
    with db_conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO predictions "
            "(request_id, pred_label, ticket_enc, product_purchased) VALUES (?, ?, ?, ?)",
            (rid, pred, blob, product),
        )

    PREDICTIONS_TOTAL.labels(label=pred).inc() # Increment the total number of predictions
    PREDICT_LATENCY_SECONDS.observe(time.perf_counter() - t0) # Observe the latency of the prediction
    return PredictResponse(
        label=pred,
        confidence=conf,
        model_version=_model_version,
        request_id=rid,
    )


def _feedback_label_pairs(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    return conn.execute(
        """
        SELECT p.pred_label, f.true_label
        FROM feedback f
        JOIN predictions p ON p.request_id = f.request_id
        """
    ).fetchall()


def _prediction_count(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()
    return int(row[0]) if row else 0


def _error_rate_known_wrong_over_predictions(
    pairs: list[tuple[str, str]], total_predictions: int
) -> float:
    """Share of all stored /predict rows that have a known label error (pred != true from feedback)."""
    if total_predictions <= 0:
        return 0.0
    wrong = sum(1 for pred, true in pairs if pred != true)
    return wrong / float(total_predictions)


def _sync_monitoring_gauges_from_db() -> tuple[int, float, float]:
    """Set Prometheus gauges from current DB (respects min_feedback_pairs for error gauge). Returns
    (n_feedback_pairs, raw_error_rate, raw_psi) for API / retrain logic.
    """
    key = os.environ.get("FERNET_KEY")
    p_mon = load_params()
    min_fb = int(p_mon["monitoring"].get("min_feedback_pairs_for_monitoring", 10))
    with db_conn() as conn:
        pairs = _feedback_label_pairs(conn)
        total_preds = _prediction_count(conn)
    n_pairs = len(pairs)
    err_raw = _error_rate_known_wrong_over_predictions(pairs, total_preds)
    enough = n_pairs >= min_fb

    ERROR_RATE_ROLLING.set(err_raw if enough else 0.0)

    psi_val = 0.0
    psi_metric = 0.0
    baseline_path = repo_root() / p_mon["paths"]["baselines_path"]
    if baseline_path.exists():
        with db_conn() as conn2:
            recent = conn2.execute(
                "SELECT ticket_enc, pred_label FROM predictions ORDER BY rowid DESC LIMIT 200"
            ).fetchall()
        texts: list[str] = []
        labels: list[str] = []
        for enc, lab in recent:
            labels.append(str(lab))
            if enc and key:
                try:
                    from src.security import decrypt_text

                    texts.append(decrypt_text(enc, key))
                except Exception:
                    texts.append("")
            else:
                texts.append("")
        if any(texts):
            base = drift_lib.load_baseline(baseline_path)
            psi_val = drift_lib.max_psi_vs_baseline(base, texts, labels)
            psi_metric = psi_val
    DRIFT_PSI.set(psi_metric)
    return n_pairs, err_raw, psi_val


def _maybe_write_retrain_flag(error_rate: float, psi: float) -> None:
    p = load_params()
    thr_e = float(p["monitoring"]["error_rate_threshold"]) # Get the error rate threshold from the parameters
    thr_p = float(p["monitoring"]["psi_threshold"]) # Get the PSI threshold from the parameters
    if error_rate > thr_e or psi > thr_p: # If the error rate is greater than the threshold or the PSI is greater than the threshold, write the retrain flag
        flag = _retrain_flag_path()
        flag.parent.mkdir(parents=True, exist_ok=True) 
        flag.write_text("1", encoding="utf-8") # Write the retrain flag
        log.warning("Retrain flag set (error_rate=%s psi=%s)", error_rate, psi) # Log the retrain flag


@app.post("/feedback", response_model=FeedbackResponse)
def feedback(req: FeedbackRequest) -> FeedbackResponse:
    key = os.environ.get("FERNET_KEY")
    if not key:
        log.warning("FERNET_KEY not set; feedback still accepted but no encryption for extra text")

    with db_conn() as conn: # Connect to the database
        conn.execute(
            "INSERT OR REPLACE INTO feedback (request_id, true_label) VALUES (?, ?)",
            (req.request_id, req.true_label), # Insert the request ID and true label into the feedback table
        )
        if req.ticket_text and key:
            blob = encrypt_text(req.ticket_text, key) # Encrypt the ticket text
            conn.execute(
                "UPDATE predictions SET ticket_enc = COALESCE(ticket_enc, ?) WHERE request_id = ?", # Update the ticket text in the predictions table
                (blob, req.request_id), # Update the ticket text in the predictions table
            )
    FEEDBACK_TOTAL.inc() # Increment the total number of feedback rows
    n_pairs, err_raw, psi_val = _sync_monitoring_gauges_from_db()
    min_fb = int(load_params()["monitoring"].get("min_feedback_pairs_for_monitoring", 10))
    enough = n_pairs >= min_fb
    err_for_flag = err_raw if enough else 0.0
    psi_for_flag = psi_val if enough else 0.0
    _maybe_write_retrain_flag(err_for_flag, psi_for_flag)
    return FeedbackResponse(
        status="ok",
        error_rate=err_raw if enough else None,
        feedback_pairs=n_pairs,
    )


@app.get("/metrics")
def metrics() -> Response: # Metrics endpoint to return the metrics in Prometheus format
    try:
        _sync_monitoring_gauges_from_db()
    except Exception as exc:
        log.warning("Monitoring gauge sync on /metrics failed: %s", exc)
    data = generate_latest() # Generate the latest metrics in Prometheus format
    return Response(content=data, media_type=CONTENT_TYPE_LATEST) # Return the metrics in Prometheus format


@app.post("/webhooks/alertmanager/trigger-ingestion")
async def alertmanager_trigger_ingestion(request: Request) -> dict:
    """Alertmanager webhook target: Airflow expects JSON ``{"conf": {}}``, not Alertmanager's payload."""
    await request.body()
    base = os.environ.get("AIRFLOW_BASE_URL", "http://airflow:8080").rstrip("/")
    dag_id = os.environ.get("AIRFLOW_TRIGGER_DAG_ID", "ingestion_pipeline")
    user = os.environ.get("AIRFLOW_REST_USER", "admin")
    password = os.environ.get("AIRFLOW_REST_PASSWORD", "admin")
    url = f"{base}/api/v1/dags/{dag_id}/dagRuns"
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            r = await client.post(
                url,
                json={"conf": {}},
                auth=(user, password),
                headers={"Accept": "application/json"},
            )
    except httpx.RequestError as exc:
        log.warning("Airflow trigger failed: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    if r.status_code >= 400:
        log.warning("Airflow trigger HTTP %s: %s", r.status_code, r.text[:800])
        raise HTTPException(status_code=502, detail=r.text[:500])
    return {"status": "ok", "airflow_status": r.status_code}
