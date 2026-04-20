FROM python:3.11-slim

RUN pip install --no-cache-dir "mlflow>=2.10,<3"

RUN mkdir -p /mlruns

EXPOSE 5000
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", "--backend-store-uri", "file:/mlruns", "--default-artifact-root", "file:/mlruns"]
