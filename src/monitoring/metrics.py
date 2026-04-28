"""Prometheus metrics for FastAPI (counters, histograms, gauges)."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

PREDICTIONS_TOTAL = Counter( # Counter for the total predictions
    "ticket_predictions_total",
    "Total predictions",
    labelnames=("label",),
)
FEEDBACK_TOTAL = Counter( # Counter for the total feedback rows stored
    "ticket_feedback_total",
    "Total feedback rows stored",
)
PREDICT_LATENCY_SECONDS = Histogram( # Histogram for the latency of the predict handler
    "ticket_predict_latency_seconds",
    "Latency of /predict handler",
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
ERROR_RATE_ROLLING = Gauge(
    "ticket_feedback_error_rate_rolling",
    "Known label errors (pred != true from feedback) divided by total stored /predict rows",
)
DRIFT_PSI = Gauge(
    "ticket_drift_psi_max",
    "Max PSI vs training baseline on recent prediction traffic (char length + label distribution)",
)
