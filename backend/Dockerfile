FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY backend/requirements.txt ./requirements.txt

RUN pip install --no-cache-dir --default-timeout=300 --retries=10 -r requirements.txt

COPY backend/ ./backend/
COPY ml/artifacts/ ./ml/artifacts/
COPY ml/config/ ./ml/config/

EXPOSE 8000

CMD ["sh", "-c", "python -m backend.init_db && uvicorn backend.app.main:app --host 0.0.0.0 --port 8000"]