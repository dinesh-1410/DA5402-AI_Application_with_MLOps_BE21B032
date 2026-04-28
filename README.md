# DA5402 - AI Application with MLOps - Customer Response Ticket Classifier

Local-first multi-class text classifier (**TF-IDF + Logistic Regression**) for CRM support tickets, with **FastAPI** inference, **Streamlit** UI, **DVC** pipelines, **MLflow** tracking, **Airflow** orchestration, and **Prometheus/Grafana** monitoring.

## Quick start

1. **Python env**

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **DVC**

   ```powershell
   dvc init
   ```

3. **Secrets & TLS**

   ```powershell
   python scripts/generate_fernet_key.py >> .env
   # TLS files for nginx (required for https://localhost/ — not committed to git):
   .\scripts\generate_certs.ps1
   # Or Git Bash / WSL:  bash scripts/generate_certs.sh
   ```

4. **Data** — we use the **Bitext Customer Support** dataset on HuggingFace ([page](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)). Real customer-support utterances with 11 Customer Relationship Management (CRM) categories (ACCOUNT, ORDER, REFUND, …). **Feature map:** \(X\) = `Product Purchased` + `Ticket Subject` + `Ticket Description` \(y\) = `Ticket Type` (mapped from Bitext `category`).

   ```powershell
   py -3.12 scripts/fetch_bitext.py
   py -3.12 -m dvc add data/raw/tickets.csv
   ```

5. **Pipeline**

   Create the feedback SQLite file once (DVC `ingest` depends on it). Same schema as the API.

   ```powershell
   py -3.12 scripts/ensure_feedback_db.py
   ```

   `dvc.yaml` uses **`python3`** so **Airflow** (Linux) and CI can run pipelines. On **Windows**, use a 3.12 venv so `python3`/`python` works, or run `dvc` via `py -3.12 -m dvc ...` after ensuring `python3` is on PATH (e.g. same venv).

   ```powershell
   python3 -m dvc repro
   # or, from an activated .venv where python is 3.12:
   dvc repro
   ```

6. **Docker stack** (nginx, backend, frontend, mlflow, airflow, prometheus, grafana)

   ```powershell
   docker compose build
   docker compose up -d
   ```

## URLs (compose)

| Service    | URL |
|-----------|-----|
| App (HTTPS) | `https://localhost/` (accept self-signed cert) |
| MLflow | `http://localhost:5000` |
| Airflow     | `http://localhost:8080` |
| Prometheus  | `http://localhost:9090` |
| Alertmanager | `http://localhost:9093` |
| Grafana     | `http://localhost:3001` (host port avoids clashes with other apps on **3000**; set `GRAFANA_HOST_PORT` in `.env` to change) |

## Open MLflow UI

- **With Docker Compose (recommended):** start stack with `docker compose up -d`, then open `http://localhost:5000`.
- **Without Docker (local run):**
  ```powershell
  py -3.12 -m mlflow ui --backend-store-uri "file:./mlruns" --host 127.0.0.1 --port 5000
  ```
  Then open `http://127.0.0.1:5000`.

## Design

- **Loose coupling:** Streamlit calls the backend only via `BACKEND_URL` (REST).
- **Feature vs model:** TF-IDF fitting is a separate DVC stage from LR training.
- **Security:** Fernet encryption for feedback text at rest; TLS termination at nginx.
- **Event-driven retraining:** Prometheus alert rules on `ticket_drift_psi_max` (>0.25) and `ticket_feedback_error_rate_rolling` (>5%) → **Alertmanager** webhook → **backend** `POST /webhooks/alertmanager/trigger-ingestion` → Airflow `POST .../dagRuns` with body `{"conf":{}}` (Alertmanager’s native payload is not valid for Airflow). Set **`AIRFLOW_REST_USER`** / **`AIRFLOW_REST_PASSWORD`** in `.env` to match your Airflow UI user.
- **Secrets in Alertmanager:** Alertmanager has no native env-var expansion. The compose stack builds a small wrapper (`docker/alertmanager.Dockerfile`) that runs `envsubst` over **`alertmanager/alertmanager.yml.template`** at startup. Edit the template; put real SMTP and email values in **`.env`** (`SMTP_*`, `ALERT_EMAIL_TO`). The rendered `alertmanager/alertmanager.yml` is **gitignored**.

See `docs/` for architecture, HLD, LLD, test plan, and user manual.

## Tests

```powershell
pytest tests/ -v
```
