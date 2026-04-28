# Architecture diagram

**Raw data:** \(X\) text = `Ticket Description` only (see `docs/data_provenance.md`); \(y\) = `Ticket Type`. `Product Purchased` is collected by the UI and stored with `request_id` as business metadata, not as a model feature.

## Diagram (Mermaid)

```mermaid
flowchart LR
  User[User_Browser] -->|HTTPS_443| Nginx
  Nginx -->|HTTP_8501| Streamlit
  Streamlit -->|REST_BACKEND_URL| Backend
  Nginx -->|HTTP_8000_api| Backend
  Backend -->|joblib| Artifacts[models/]
  Backend -->|Fernet_SQLite| Feedback[data/feedback]
  Backend -->|GET_metrics| Prometheus
  Prometheus --> Grafana
  Prometheus -->|PSI_or_error_breach| Alertmanager
  Alertmanager -->|SMTP_email| OnCall[(On-call)]
  Alertmanager -->|webhook_alert_body| Backend
  Backend -->|POST_/dagRuns_conf| Airflow
  Airflow -->|dvc_repro_ingest_features| DVC[dvc.yaml]
  Airflow -->|TriggerDagRunOperator| Retrain[retraining_pipeline]
  Retrain -->|dvc_repro_train_eval| DVC
  DVC --> MLflow[MLflow_tracking]
  Ingest[src/data/ingest.py] -->|merge_feedback| Feedback
```

## Blocks

| Block | Role |
|-------|------|
| **Nginx** | TLS termination (self-signed cert), routes `/` to Streamlit and `/api/*` to FastAPI. |
| **Streamlit** | Non-technical UI; **only** talks to FastAPI via `BACKEND_URL` (loose coupling). |
| **FastAPI** | `/predict`, `/feedback`, `/health`, `/ready`, `/metrics`, **`POST /webhooks/alertmanager/trigger-ingestion`** (Alertmanager → Airflow bridge); loads TF-IDF + LR from disk. |
| **DVC** | DAG for ingest → features → train → evaluate; versions data/model artifacts. |
| **MLflow** | Experiment tracking + model registry (`ticket-classifier`). |
| **Airflow** | `ingestion_pipeline` (triggered only after **backend** forwards a valid DAG-run to the REST API; merges feedback → features → validate → TriggerDagRunOperator), `retraining_pipeline` (train → evaluate). |
| **Alertmanager** | Receives Prometheus alerts; **webhook targets the backend**, not Airflow directly; also SMTP to on-call. Config rendered from **`alertmanager.yml.template`** + `.env`. |
| **Prometheus / Grafana** | Scrapes `/metrics`; dashboards for latency, errors, drift PSI. |
| **SQLite + Fernet** | Encrypted ticket text at rest in feedback DB. |
