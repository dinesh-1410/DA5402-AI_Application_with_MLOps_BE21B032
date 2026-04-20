"""FastAPI inference API: /health, /ready, /predict, /feedback, /metrics."""

from __future__ import annotations

import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException, Response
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
        conn.execute( # Execute the SQL statement to create the predictions table
            """
            CREATE TABLE IF NOT EXISTS predictions (
                request_id TEXT PRIMARY KEY, 
                pred_label TEXT NOT NULL,
                ticket_enc BLOB,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        conn.execute( # Execute the SQL statement to create the feedback table
            """
            CREATE TABLE IF NOT EXISTS feedback (
                request_id TEXT PRIMARY KEY,
                true_label TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            """
        )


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

    with db_conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO predictions (request_id, pred_label, ticket_enc) VALUES (?, ?, ?)",
            (rid, pred, blob),
        )

    PREDICTIONS_TOTAL.labels(label=pred).inc() # Increment the total number of predictions
    PREDICT_LATENCY_SECONDS.observe(time.perf_counter() - t0) # Observe the latency of the prediction
    return PredictResponse(
        label=pred,
        confidence=conf,
        model_version=_model_version,
        request_id=rid,
    )


def _rolling_error_rate(conn: sqlite3.Connection) -> float:
    rows = conn.execute( # Execute the SQL statement to get the predictions and feedback rows and join them on the request ID
        """
        SELECT p.pred_label, f.true_label
        FROM feedback f
        JOIN predictions p ON p.request_id = f.request_id
        """
    ).fetchall()
    if not rows:
        return 0.0 # Return 0.0 if there are no rows
    wrong = sum(1 for pred, true in rows if pred != true) # Count the number of wrong predictions
    return wrong / len(rows) # Return the rolling error rate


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
        err = _rolling_error_rate(conn) # Get the rolling error rate

    FEEDBACK_TOTAL.inc() # Increment the total number of feedback rows
    ERROR_RATE_ROLLING.set(err) # Set the rolling error rate

    # Drift gauge from last N predictions that have ciphertext or from feedback labels only
    psi_val = 0.0 # Initialize the PSI value to 0.0
    baseline_path = repo_root() / load_params()["paths"]["baselines_path"]
    if baseline_path.exists(): # If the baseline path exists, get the required values to calculate the PSI 
        with db_conn() as conn2: # Open a new database connection since the previous one is already closed
            recent = conn2.execute( # Execute the SQL statement to get the recent predictions
                "SELECT ticket_enc, pred_label FROM predictions ORDER BY rowid DESC LIMIT 200" # Get the 200 most recent predictions from the predictions table
            ).fetchall()
        texts: list[str] = []
        labels: list[str] = []
        for enc, lab in recent: # Iterate over the recent predictions
            labels.append(str(lab)) # Append the predicted label to the labels list
            if enc and key: # If the encrypted text and key are not None, decrypt the text
                try:
                    from src.security import decrypt_text

                    texts.append(decrypt_text(enc, key)) # Decrypt the text
                except Exception: 
                    texts.append("") # Append an empty string to the texts list (if the decryption fails)
            else:
                texts.append("") # Append an empty string to the texts list (if the key is not set)
        if any(texts): # If there are any texts, load the baseline and calculate the PSI value
            base = drift_lib.load_baseline(baseline_path) # Load the baseline
            psi_val = drift_lib.max_psi_vs_baseline(base, texts, labels) # Calculate the PSI value
            DRIFT_PSI.set(psi_val) # Set the PSI value

    _maybe_write_retrain_flag(err, psi_val)
    return FeedbackResponse(status="ok", error_rate=err)


@app.get("/metrics")
def metrics() -> Response: # Metrics endpoint to return the metrics in Prometheus format
    data = generate_latest() # Generate the latest metrics in Prometheus format
    return Response(content=data, media_type=CONTENT_TYPE_LATEST) # Return the metrics in Prometheus format
