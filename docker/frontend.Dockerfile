FROM python:3.11-slim

WORKDIR /app

# Slow networks: avoid pip ReadTimeoutError on files.pythonhosted.org
ENV PIP_DEFAULT_TIMEOUT=300
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --default-timeout=300 --retries=10 --prefer-binary \
        "streamlit>=1.31" "requests>=2.31" "pyyaml>=6.0"

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

EXPOSE 8501
CMD ["streamlit", "run", "src/frontend/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
