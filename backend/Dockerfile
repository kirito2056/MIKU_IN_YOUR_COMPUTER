FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8

WORKDIR /app/backend

COPY requirements.txt .
RUN grep -vE '^(mediapipe|opencv-python)' requirements.txt > requirements-server.txt \
    && pip install --no-cache-dir -r requirements-server.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
