# Low-Level Design (LLD) — REST API

Base URL inside Docker network: `http://backend:8000`. Via nginx: `https://localhost/api/...` (prefix stripped).

## Endpoints

| Method | Path | Request body | Success | Errors |
|--------|------|--------------|---------|--------|
| GET | `/health` | — | `200` `{"status":"ok"}` | — |
| GET | `/ready` | — | `200` `{"status":"ready"}` | `503` if vectorizer/classifier not loaded |
| POST | `/predict` | `{"text": string, "product_purchased"?: string}` | `200` `PredictResponse` | `400` empty text; `503` model missing |
| POST | `/feedback` | `{"request_id": string, "true_label": string, "ticket_text"?: string}` | `200` `FeedbackResponse` | `422` validation |
| POST | `/webhooks/alertmanager/trigger-ingestion` | Prometheus Alertmanager webhook JSON (payload ignored for trigger) | `200` after Airflow accepts DAG run `ingestion_pipeline` | `502` upstream; `401` if Airflow rejects auth |
| GET | `/metrics` | — | `200` Prometheus text | — |

**Alertmanager bridge:** Airflow REST API requires `POST …/dagRuns` with `{"conf":{}}` and basic auth. Alertmanager’s notifier body is not valid for that endpoint, so **`alertmanager.yml.template`** POSTs to **`/webhooks/alertmanager/trigger-ingestion`** on the backend; the backend calls Airflow (`AIRFLOW_BASE_URL`, `AIRFLOW_TRIGGER_DAG_ID`, `AIRFLOW_REST_USER` / `AIRFLOW_REST_PASSWORD` from `.env`).

## Schemas (Pydantic)

### PredictResponse

- `label` (string): predicted department / ticket type.
- `confidence` (float): max predicted probability.
- `model_version` (string): from env `MODEL_VERSION`.
- `request_id` (string): UUID for feedback correlation.

### FeedbackResponse

- `status` (string): `"ok"`.
- `error_rate` (float | null): **known wrong labels / total stored `/predict` rows** once `monitoring.min_feedback_pairs_for_monitoring` is satisfied; else null. The numerator counts feedback rows where `pred_label != true_label`.
- `feedback_pairs` (int): number of prediction+feedback join rows (each supplies a label for error checks; denominator for the rate is total rows in `predictions`).

## Side effects

- `/predict` inserts row into SQLite `predictions` (`request_id`, `pred_label`, optional encrypted `ticket_enc`, optional `product_purchased`).
- `/feedback` upserts `feedback`, updates Prometheus gauges, may create `triggers/retrain.flag`.
- `/webhooks/alertmanager/trigger-ingestion` does not persist data; it POSTs a DAG run to Airflow when called by Alertmanager.
