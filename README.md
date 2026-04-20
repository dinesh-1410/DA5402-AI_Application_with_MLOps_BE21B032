# DA5402 - AI Application with MLOps - Customer Response Ticket Classifier

Local-first multi-class text classifier (**TF-IDF + Logistic Regression**) for CRM support tickets, with **FastAPI** inference, **Streamlit** UI, **DVC** pipelines, **MLflow** tracking, **Airflow** orchestration, and **Prometheus/Grafana** monitoring.

## Quick start

1. **Python env**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements-dev.txt
   ```

2. **DVC**

   ```powershell
   dvc init
   ```

3. **Secrets & TLS**

   ```powershell
   python scripts/generate_fernet_key.py >> .env
   # Git Bash or WSL:
   bash scripts/generate_certs.sh
   ```

4. **Data** — use Kaggle [Customer Support Ticket Dataset](https://www.kaggle.com/datasets/suraj520/customer-support-ticket-dataset). **Feature map:** \(X\) = `Product Purchased` + `Ticket Subject` + `Ticket Description` (concatenated in ingest); \(y\) = `Ticket Type`. Or run:

   ```powershell
   python scripts/download_data.py
   dvc add data/raw/tickets.csv
   ```

5. **Pipeline**

   On **Windows**, stages use the `py -3` launcher (see `dvc.yaml`). On Linux/macOS, change commands to `python3` or activate a venv where `python` is correct.

   ```powershell
   py -3 -m dvc repro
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
| Grafana     | `http://localhost:3000` |

## Design

- **Loose coupling:** Streamlit calls the backend only via `BACKEND_URL` (REST).
- **Feature vs model:** TF-IDF fitting is a separate DVC stage from LR training.
- **Security:** Fernet encryption for feedback text at rest; TLS termination at nginx.
- **Event-driven retraining:** Prometheus alert rules on `ticket_drift_psi_max` (>0.25) and `ticket_feedback_error_rate_rolling` (>5%) → **Alertmanager** webhook → `POST /api/v1/dags/ingestion_pipeline/dagRuns`. The ingestion DAG **merges human-verified feedback** into the training set, then uses `TriggerDagRunOperator` to kick off `retraining_pipeline`. Alertmanager also sends an SMTP notification.

See `docs/` for architecture, HLD, LLD, test plan, and user manual.

## Tests

```powershell
pytest tests/ -v
```
