FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8

ARG PROJECT_ROOT=/app
WORKDIR ${PROJECT_ROOT}/backend

COPY requirements.txt .
RUN sed -e '/^mediapipe==/d' -e 's/^opencv-python==/opencv-python-headless==/' requirements.txt > requirements-server.txt \
    && pip install --no-cache-dir -r requirements-server.txt \
    && python -c "import cv2"

COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
