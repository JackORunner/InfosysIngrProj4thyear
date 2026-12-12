# syntax=docker/dockerfile:1
# Multi-stage: trainer (навчання під час docker build) -> runtime (лише модель і код інференсу)

# ================= Stage 1: trainer =================
FROM python:3.10-slim AS trainer
WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-train.txt .
RUN pip install --no-cache-dir -r requirements-train.txt

COPY src/ ./src/
# Параметри навчання: у CI зменшуються через --build-arg
ARG EPOCHS=10
ARG MAX_PER_CLASS=0
ARG MODEL_VERSION=1.0.0
# Датасет у кеші BuildKit: завантажується один раз і не потрапляє в жоден шар образу
RUN --mount=type=cache,target=/data,id=speechcommands \
    python -m src.train --classes yes no up down --epochs ${EPOCHS} --seed 42 \
        --max-per-class ${MAX_PER_CLASS} --version ${MODEL_VERSION} \
        --data-root /data --out /build/artifacts

# ================= Stage 2: runtime =================
FROM python:3.10-slim AS runtime
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ ./src/
COPY --from=trainer /build/artifacts ./artifacts

ENV MODEL_PATH=/app/artifacts/model.pt \
    PORT=8000 \
    LOG_LEVEL=INFO \
    PYTHONUNBUFFERED=1

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT}"]
