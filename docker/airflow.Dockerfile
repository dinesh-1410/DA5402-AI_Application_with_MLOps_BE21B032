# Airflow 2.10.4 on Python 3.12
FROM apache/airflow:2.10.4-python3.12

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

USER airflow
COPY requirements-airflow.txt /requirements-airflow.txt
ENV PIP_DEFAULT_TIMEOUT=300
RUN pip install --no-cache-dir --default-timeout=300 --retries=10 --prefer-binary \
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-2.10.4/constraints-3.12.txt" \
    -r /requirements-airflow.txt
