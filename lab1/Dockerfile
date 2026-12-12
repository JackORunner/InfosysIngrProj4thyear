# ЛР №1: одне середовище для навчання, інференсу і тестування.
# Навчання:  docker run --rm -v <data>:/data -v ${PWD}/artifacts:/app/artifacts kws-lab1 python -m src.train --data-root /data --out /app/artifacts
# Сервіс:    docker run -d -p 8000:8000 -v ${PWD}/artifacts:/app/artifacts kws-lab1
FROM python:3.10-slim
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY samples/ ./samples/

ENV MODEL_PATH=/app/artifacts/model.pt PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
