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
ERROR_RATE_ROLLING = Gauge( # Gauge for the rolling error rate from feedback (pred != true)
    "ticket_feedback_error_rate_rolling",
    "Rolling error rate from feedback (pred != true)",
)
DRIFT_PSI = Gauge( # Gauge for the maximum PSI across monitored univariate features
    "ticket_drift_psi_max",
    "Maximum PSI across monitored univariate features",
)
