# DA5402 — Customer Response Ticket Classifier (MLOps Project)

Course: DA5402 — AI Application with MLOps  
Author: Saggurthi Dinesh 
Roll Number : BE21B032
Repo tag for submission: `da5402-submission`

A local-first multi-class text classifier that routes CRM support tickets to one of 11 ticket types. The model is **TF-IDF + Logistic Regression** (sparse, CPU-only). The serving layer is a small **FastAPI** app behind **nginx (TLS)** with a **Streamlit** UI. Pipelines are reproducible via **DVC**; runs and the registered model are tracked in **MLflow**. **Airflow** orchestrates ingestion and retraining. **Prometheus + Grafana + Alertmanager** handle metrics, dashboards, and event-driven retraining triggers.

---

## 1. What is in this repository

| Area | Where |
|------|-------|
| Backend (FastAPI) | `src/backend/fastapi_app.py`, `src/backend/schemas.py` |
| Frontend (Streamlit) | `src/frontend/streamlit_app.py`, `src/frontend/user_manual.md` |
| Data ingestion + validation | `src/data/ingest.py`, `src/data/validate.py` |
| Features (TF-IDF + drift baseline) | `src/features/build_features.py`, `src/features/preprocess.py`, `src/features/drift_baseline.py` |
| Train / evaluate | `src/models/train.py`, `src/models/evaluate.py` |
| Monitoring metrics + drift | `src/monitoring/metrics.py`, `src/monitoring/drift.py` |
| Encryption helpers | `src/security.py` |
| Airflow DAGs | `airflow/dags/ingestion_dag.py`, `airflow/dags/retraining_dag.py` |
| Prometheus / Alertmanager / Grafana | `prometheus/`, `alertmanager/alertmanager.yml.template`, `grafana/` |
| Docker | `docker/`, `docker-compose.yml` |
| nginx (TLS) | `nginx/nginx.conf`, `scripts/generate_certs.*` |
| DVC pipeline | `dvc.yaml`, `dvc.lock`, `params.yaml` |
| Tests | `tests/` |
| CI | `.github/workflows/ci.yml` |
| Report + diagram (LFS) | `DA5402_AI_Application_Project_Report_BE21B032.pdf`, `docs/Architecture Overview.jpeg` |
| Design docs | `docs/hld.md`, `docs/lld.md`, `docs/architecture_diagram.md`, `docs/test_plan.md`, `docs/data_provenance.md`, `docs/prometheus_queries.md`, `docs/user_manual.md` |

Large binary assets (PDFs, JPEGs) are stored with **Git LFS**. The raw dataset lives outside Git and is reproduced via the fetch script + DVC pointer (`data/raw/tickets.csv.dvc`).

---

## 2. Prerequisites

- Python 3.12 (a `.venv` is recommended)
- Git + Git LFS (`git lfs install` once per machine)
- Docker Desktop (for the full compose stack)
- DVC ≥ 3 (`pip install -r requirements.txt` brings it in)

---

## 3. Setup (local)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Generate the secrets file once:

```powershell
copy .env.example .env
python scripts/generate_fernet_key.py >> .env
```

Generate self-signed TLS certs for nginx (only needed for `https://localhost/`):

```powershell
.\scripts\generate_certs.ps1
# or: bash scripts/generate_certs.sh
```

Pull the dataset (Bitext customer-support corpus on HuggingFace) and create the SQLite feedback DB the ingest stage depends on:

```powershell
py -3.12 scripts/fetch_bitext.py
py -3.12 scripts/ensure_feedback_db.py
```

Run the full DVC pipeline (ingest → features → train → evaluate):

```powershell
dvc repro
```

`dvc.yaml` invokes `python3` so the same file works inside Linux containers (Airflow + CI). On Windows, an active 3.12 venv is enough.

---

## 4. Run with Docker Compose (recommended for evaluation)

```powershell
docker compose build
docker compose up -d
```

Services exposed on the host:

| Service | URL | Notes |
|---------|-----|-------|
| App (HTTPS) | `https://localhost/` | nginx TLS terminator; routes `/api/*` to FastAPI and `/` to Streamlit |
| FastAPI (direct) | `http://localhost:8000` | Useful for `curl` / Prometheus debugging |
| MLflow | `http://localhost:5000` | Tracking + registered model |
| Airflow | `http://localhost:8080` | DAGs `ingestion_pipeline`, `retraining_pipeline` |
| Prometheus | `http://localhost:9090` | Scrapes `backend:8000/metrics` |
| Alertmanager | `http://localhost:9093` | Webhook + email |
| Grafana | `http://localhost:3001` | Container 3000 mapped to host 3001 to avoid clashes; override with `GRAFANA_HOST_PORT` |

Default admin credentials live in `.env` (`GF_*`, `AIRFLOW_REST_*`). Replace before any non-demo use.

---

## 5. Architecture (short version)

```
Streamlit ──HTTP──> FastAPI ──> sklearn pipeline (TF-IDF + LR)
                       │
                       ├── SQLite (predictions, feedback) — ticket text encrypted with Fernet
                       └── /metrics ──> Prometheus ──> Grafana
                                              │
                                              └── alert breach ──> Alertmanager
                                                                       │
                                                                       └── webhook ──> FastAPI bridge
                                                                                          │
                                                                                          └── Airflow REST: trigger ingestion_pipeline
                                                                                                                 │
                                                                                                                 └── DVC: ingest → features → validate → retraining_pipeline (train → evaluate)
```

The diagram and Mermaid source live in `docs/architecture_diagram.md` and `docs/Architecture Overview.jpeg`. HLD/LLD are in `docs/hld.md` and `docs/lld.md`.

A few non-obvious design decisions worth flagging for evaluation:

- **Alertmanager → Airflow bridge.** Alertmanager’s native webhook body is not what Airflow’s DAG-run REST endpoint expects (`{"conf": {}}`, basic auth). The backend exposes `POST /webhooks/alertmanager/trigger-ingestion`; Alertmanager hits that, the backend translates and forwards to Airflow. This is documented under the LLD endpoint table and tested manually via the `test_plan.md` checklist.
- **Encryption at rest.** Feedback ticket text is stored as a Fernet ciphertext blob in SQLite. The key is supplied via `FERNET_KEY` in `.env`; if missing, the API still works but logs a warning and stores plaintext (explicit degraded mode).
- **Feature/model split.** TF-IDF fitting and LR training are separate DVC stages with separate `dvc.lock` hashes. Changing TF-IDF parameters in `params.yaml` invalidates only `features` and `train` downstream.
- **Drift baseline as part of features stage.** `models/baselines/feature_stats.json` (text length distribution + label proportions) is rebuilt whenever features rebuild.

---

## 6. REST API (LLD summary)

Base URL inside Docker network is `http://backend:8000`; via nginx it is `https://localhost/api/...` with the prefix stripped.

| Method | Path | Body | Returns |
|--------|------|------|---------|
| GET | `/health` | — | `200 {"status":"ok"}` |
| GET | `/ready` | — | `200` once vectorizer/classifier are loaded; `503` otherwise |
| POST | `/predict` | `{"text": str, "product_purchased"?: str}` | label, confidence, model_version, request_id |
| POST | `/feedback` | `{"request_id": str, "true_label": str, "ticket_text"?: str}` | status, error_rate (or null), feedback_pairs |
| POST | `/webhooks/alertmanager/trigger-ingestion` | Alertmanager payload (ignored) | `200` after Airflow accepts the DAG run; `502` on upstream failure |
| GET | `/metrics` | — | Prometheus text exposition |

Schemas: `src/backend/schemas.py`. Endpoint behaviour, error semantics, and side effects: `docs/lld.md`.

---

## 7. Monitoring & alerts

Prometheus metrics exposed by the backend:

- `ticket_predictions_total{label}` — counter per predicted class
- `ticket_predict_latency_seconds` — histogram of `/predict` handler latency
- `ticket_feedback_total` — counter of feedback submissions
- `ticket_feedback_error_rate_rolling` — gauge: known wrong labels (from feedback) divided by **total stored `/predict` rows**, gated by `min_feedback_pairs_for_monitoring`
- `ticket_drift_psi_max` — gauge: max PSI vs `models/baselines/feature_stats.json` over the last 200 predictions (text-length PSI and label-distribution PSI)

Alert rules (`prometheus/alerts.yml`):

- `ModelErrorRateHigh` — `ticket_feedback_error_rate_rolling > 0.05` for 2 minutes
- `ModelDriftHighPSI` — `ticket_drift_psi_max > 0.25` for 1 minute

Both alerts carry `pipeline=ingestion_pipeline` so Alertmanager routes them to the backend webhook receiver and an email receiver. SMTP and recipient values come from `.env`; the YAML is rendered from `alertmanager/alertmanager.yml.template` at container start (the rendered file is gitignored).

Grafana dashboard: `grafana/dashboards/fastapi_dashboard.json` — p95 latency, predictions/sec by label, rolling error rate, max PSI.

A short list of useful PromQL one-liners is in `docs/prometheus_queries.md`.

---

## 8. Retraining (event-driven + manual)

Primary path is event-driven:

1. Prometheus fires `ModelDriftHighPSI` or `ModelErrorRateHigh`.
2. Alertmanager calls the backend webhook.
3. Backend POSTs `{"conf": {}}` to Airflow (`AIRFLOW_BASE_URL`, `AIRFLOW_TRIGGER_DAG_ID`, `AIRFLOW_REST_USER`/`AIRFLOW_REST_PASSWORD`).
4. `ingestion_pipeline` runs `dvc repro ingest → dvc repro features → validate.py`.
5. On success, it triggers `retraining_pipeline` (`dvc repro train → dvc repro evaluate`).

A secondary mechanism (`_maybe_write_retrain_flag` in `fastapi_app.py`) writes `triggers/retrain.flag` when thresholds are breached during a feedback POST. Useful for environments without Alertmanager.

Thresholds are centralised in `params.yaml` under `monitoring:`.

---

## 9. Evaluation evidence (where to look)

| Requirement | Evidence |
|-------------|----------|
| Working hold-out F1 ≥ 0.85 | `models/metrics.json` (current weighted F1 ≈ 0.998 on Bitext hold-out) and `models/confusion_matrix.png` |
| MLflow tracking | Each `train`/`evaluate` run logs hyperparameters, metrics, artifacts; runs tagged with `git_commit`/`dvc_stage`. UI on `http://localhost:5000`. Promotion gate: registers `ticket-classifier` only if test F1 ≥ 0.85. |
| DVC pipeline reproducibility | `dvc.yaml`, `dvc.lock` |
| Data lineage / provenance | `docs/data_provenance.md`, `data/raw/tickets.csv.dvc` |
| Encryption | `src/security.py`, `predictions.ticket_enc` BLOB column |
| TLS | `nginx/nginx.conf`, `scripts/generate_certs.*` |
| Drift baseline | `src/features/drift_baseline.py`, `models/baselines/feature_stats.json` |
| Drift detection at runtime | `src/monitoring/drift.py`, `src/backend/fastapi_app.py::_sync_monitoring_gauges_from_db` |
| CI | `.github/workflows/ci.yml` runs `pytest` on push/PR to `main` |
| Tests | `tests/` (preprocess, drift, features, ingest, API) |
| Manual demo checklist | `docs/test_plan.md` |
| Project report | `DA5402_AI_Application_Project_Report_BE21B032.pdf` (LFS) |

---

## 10. Tests

```powershell
py -3.12 -m pytest tests/ -v
```

The API tests boot a `TestClient`, write a temporary `params.yaml` and a synthetic baseline, fit a tiny in-memory model, and exercise `/health`, `/ready`, `/predict`, `/feedback`, `/metrics`. One test specifically locks down the new error-rate definition (known wrong / total predictions) so the metric semantics cannot regress silently.

---

## 11. Submission notes

- Tag `da5402-submission` points at the submission commit on `main`.
- Report PDFs and the architecture JPEG are tracked via Git LFS (`.gitattributes`).
- Raw dataset is **not** committed; reproduce via `scripts/fetch_bitext.py` then `dvc repro`.

---

## 12. Limitations 

- Single-machine, on-prem demo stack. 
- Self-signed certs are only suitable for local demo. CA-issued certs would replace `nginx/certs/*` in production.
