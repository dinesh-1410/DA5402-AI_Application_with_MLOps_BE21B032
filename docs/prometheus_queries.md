# Prometheus queries (ticket classifier stack)

Use in the Prometheus UI at `http://localhost:9090` (Graph → Expression). Metrics come from the `ticket_backend` job scraping `backend:8000/metrics`. See `src/monitoring/metrics.py` and `prometheus/alerts.yml`.

## Health / scrape

```promql
up{job="ticket_backend"}
```

```promql
scrape_duration_seconds{job="ticket_backend"}
```

## Predictions & feedback

```promql
ticket_predictions_total
```

```promql
sum by (label) (rate(ticket_predictions_total[5m]))
```

```promql
ticket_feedback_total
```

```promql
rate(ticket_feedback_total[5m])
```

## Latency (`/predict` histogram)

```promql
histogram_quantile(0.95, sum(rate(ticket_predict_latency_seconds_bucket[5m])) by (le))
```

```promql
rate(ticket_predict_latency_seconds_sum[5m]) / rate(ticket_predict_latency_seconds_count[5m])
```

## Drift & error rate (same signals as alerting)

`ticket_feedback_error_rate_rolling` is **(# feedback rows where pred ≠ true)** / **(COUNT of stored `/predict` rows)**. `ticket_drift_psi_max` is max PSI versus the baseline from **recent prediction traffic** (last 200 rows in `predictions`), not per-request.

```promql
ticket_drift_psi_max
```

```promql
ticket_feedback_error_rate_rolling
```

```promql
ticket_drift_psi_max > 0.25
```

```promql
ticket_feedback_error_rate_rolling > 0.05
```

## Alerts

```promql
ALERTS{alertstate="firing"}
```

## Demo tip

Generate a few predictions (and submit feedback if the UI supports it) before the demo so counters and gauges are non-stale.
