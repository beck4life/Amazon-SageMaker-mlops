FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml ./
COPY backend/src ./backend/src
COPY ml/src ./ml/src

RUN pip install --no-cache-dir uv && uv pip install --system .

ENV PYTHONPATH=/app/backend/src:/app/ml/src
EXPOSE 8000
CMD ["uvicorn", "fraud_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
