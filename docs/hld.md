# High-Level Design (HLD)

## Problem

CRM support tickets must be routed to the correct department. Manual triage is slow. Solution approach is using simple ML model (**TF-IDF + Logistic Regression**) and on-prem only.

## Goals & metrics

- **ML:** weighted F1 > 0.85 on hold-out (see `models/metrics.json`).
- **Serving:** track P95 latency via Prometheus histogram (goal P95 inference under ~500 ms under normal load).
- **Memory:** LR + sparse TF-IDF kept lightweight.

## Key design choices

1. **Kaggle feature map**  
   Target \(y\) is **`Ticket Type`**. Input text for TF-IDF is **`Ticket Description`** only (see `src/data/ingest.py` and `docs/data_provenance.md`). `Product Purchased` is collected by the UI and stored with the `request_id` in the `predictions` table for business traceability, but it is **not** a model feature.

2. **Separate feature vs model logic**  
   TF-IDF fit/transform lives in `src/features/` (DVC stage `features`). Training in `src/models/` (stage `train`). Different artifacts → clear versioning story.

3. **Loose coupling**  
   Streamlit has **no Python imports** from FastAPI, only HTTP + env `BACKEND_URL`.

4. **Reproducibility**  
   Git commit hash + MLflow run tags (`git_commit`, `dvc_stage`). DVC locks data/model lineage.

5. **Security**  
   Fernet encryption for ticket blobs in SQLite, TLS at nginx for browser traffic.

6. **Orchestration (event-driven)**  
   Prometheus evaluates alert rules on `ticket_drift_psi_max` and `ticket_feedback_error_rate_rolling`. When a threshold is breached, **Alertmanager** fires:
   - a **webhook** to the FastAPI service `POST /webhooks/alertmanager/trigger-ingestion` (Alertmanager cannot POST the JSON body Airflow expects; the backend forwards `POST /api/v1/dags/ingestion_pipeline/dagRuns` with `{"conf":{}}` and REST basic auth to Airflow—see **`AIRFLOW_REST_*`** in `.env`), and  
   - an **SMTP email** to the on-call list.

   `ingestion_pipeline` runs `dvc repro ingest` (which **merges human-verified feedback rows** into the training set), `dvc repro features`, validates the schema, then uses `TriggerDagRunOperator` to fire `retraining_pipeline` (`train` → `evaluate`). Neither DAG is on a fixed schedule.

## Failure modes

- **Model missing:** `/ready` returns 503, containers unhealthy until `dvc repro` completes.
- **Drift / errors:** error gauge = known wrong labels / stored `/predict` rows; PSI = drift on recent prediction traffic; both exposed via `/metrics`, Alertmanager routes breaches to the **backend webhook** (→ Airflow) + email.
