# Low-Level Design (LLD) — REST API

Base URL inside Docker network: `http://backend:8000`. Via nginx: `https://localhost/api/...` (prefix stripped).

## Endpoints

| Method | Path | Request body | Success | Errors |
|--------|------|--------------|---------|--------|
| GET | `/health` | — | `200` `{"status":"ok"}` | — |
| GET | `/ready` | — | `200` `{"status":"ready"}` | `503` if vectorizer/classifier not loaded |
| POST | `/predict` | `{"text": string}` | `200` `PredictResponse` | `400` empty text; `503` model missing |
| POST | `/feedback` | `{"request_id": string, "true_label": string, "ticket_text"?: string}` | `200` `{"status":"ok","error_rate": number}` | `422` validation |
| GET | `/metrics` | — | `200` Prometheus text | — |

## Schemas (Pydantic)

### PredictResponse

- `label` (string): predicted department / ticket type.
- `confidence` (float): max predicted probability.
- `model_version` (string): from env `MODEL_VERSION`.
- `request_id` (string): UUID for feedback correlation.

### FeedbackResponse

- `status` (string): `"ok"`.
- `error_rate` (float | null): fraction of feedback rows where `pred_label != true_label`.

## Side effects

- `/predict` inserts row into SQLite `predictions` (`request_id`, `pred_label`, optional encrypted `ticket_enc`).
- `/feedback` upserts `feedback`, updates Prometheus gauges, may create `triggers/retrain.flag`.
