"""Retraining pipeline — train + evaluate.

Triggered by the ingestion_pipeline DAG via TriggerDagRunOperator (preferred path),
or manually via the Airflow UI / REST API:
    POST /api/v1/dags/retraining_pipeline/dagRuns
"""

from __future__ import annotations

from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT = "/opt/project"

with DAG(
    dag_id="retraining_pipeline",
    start_date=datetime(2026, 3, 25),
    schedule=None,
    catchup=False,
    tags=["dvc", "retrain", "event-driven"],
) as dag:
    dvc_train = BashOperator(
        task_id="dvc_repro_train",
        bash_command=f"cd {PROJECT} && dvc repro train",
    )
    dvc_eval = BashOperator(
        task_id="dvc_repro_evaluate",
        bash_command=f"cd {PROJECT} && dvc repro evaluate",
    )

    dvc_train >> dvc_eval
