FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir streamlit>=1.31 requests pyyaml

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

EXPOSE 8501
CMD ["streamlit", "run", "src/frontend/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
