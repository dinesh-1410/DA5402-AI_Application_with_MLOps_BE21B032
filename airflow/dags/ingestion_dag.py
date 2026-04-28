"""Event-driven ingestion: merge feedback, rebuild features, then trigger retraining.

Triggered by Alertmanager webhook:
    POST /api/v1/dags/ingestion_pipeline/dagRuns
(or manually from the Airflow UI). Not run on a fixed schedule.
"""

from __future__ import annotations

from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator

PROJECT = "/opt/project"

with DAG(
    dag_id="ingestion_pipeline",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    tags=["dvc", "ingestion", "event-driven"],
) as dag:
    ensure_feedback_db = BashOperator(
        task_id="ensure_feedback_db",
        bash_command=f"cd {PROJECT} && python3 scripts/ensure_feedback_db.py",
    )
    dvc_ingest = BashOperator(
        task_id="dvc_repro_ingest",
        bash_command=f"cd {PROJECT} && dvc repro ingest",
    )
    dvc_features = BashOperator(
        task_id="dvc_repro_features",
        bash_command=f"cd {PROJECT} && dvc repro features",
    )
    validate = BashOperator(
        task_id="validate_interim_schema",
        bash_command=f"cd {PROJECT} && python3 src/data/validate.py",
    )
    trigger_training = TriggerDagRunOperator(
        task_id="trigger_retraining_dag",
        trigger_dag_id="retraining_pipeline",
        wait_for_completion=False,
        reset_dag_run=True,
    )

    ensure_feedback_db >> dvc_ingest >> dvc_features >> validate >> trigger_training
