FROM python:3.11-slim

ENV PIP_DEFAULT_TIMEOUT=300
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --default-timeout=300 --retries=10 --prefer-binary \
        "mlflow>=2.10,<3"

RUN mkdir -p /mlruns

EXPOSE 5000
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", "--backend-store-uri", "file:/mlruns", "--default-artifact-root", "file:/mlruns"]
