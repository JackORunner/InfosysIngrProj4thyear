"""REST API аудіокласифікатора ключових слів (FastAPI).

GET /health, GET /model-info, POST /predict (multipart, поле file з .wav).
Модель завантажується один раз під час старту; конфігурація через MODEL_PATH, METRICS_PATH, LOG_LEVEL.
"""
import io
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile

from src import data, model as model_lib

MODEL_PATH = os.environ.get("MODEL_PATH", "artifacts/model.pt")
METRICS_PATH = os.environ.get("METRICS_PATH", str(Path(MODEL_PATH).with_name("metrics.json")))
MAX_BYTES = 1_000_000  # 1 МБ: секундний WAV 16 кГц займає ~32 КБ

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
log = logging.getLogger("kws-api")
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    torch.set_num_threads(1)  # один запит = маленька модель; потоки лише додають накладні витрати
    net, classes = model_lib.load(MODEL_PATH)
    metrics = json.loads(Path(METRICS_PATH).read_text(encoding="utf-8")) if Path(METRICS_PATH).exists() else {}
    state.update(net=net, classes=classes, metrics=metrics)
    log.info("модель %s завантажено, класи %s", MODEL_PATH, classes)
    yield
    state.clear()


app = FastAPI(title="KWS API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    m = state["metrics"]
    return {
        "architecture": model_lib.ARCHITECTURE,
        "classes": state["classes"],
        "params": model_lib.count_params(state["net"]),
        "model_size_kb": round(os.path.getsize(MODEL_PATH) / 1024, 2),
        "accuracy": m.get("accuracy"),
        "epochs": m.get("epochs"),
        "dataset": m.get("dataset"),
        "model_version": m.get("model_version", "1.0.0"),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "порожній файл")
    if len(raw) > MAX_BYTES:
        raise HTTPException(400, f"файл більший за {MAX_BYTES} байт")
    t0 = time.perf_counter()
    try:
        wave = data.load_wav(io.BytesIO(raw))
    except Exception as e:  # soundfile кидає RuntimeError/LibsndfileError на не-WAV
        raise HTTPException(400, f"не вдалося прочитати аудіо як WAV: {e}")
    if wave.numel() == 0:
        raise HTTPException(400, "аудіо не містить семплів")
    with torch.no_grad():
        probs = torch.softmax(state["net"](data.features(wave).unsqueeze(0)), dim=1)[0]
    latency_ms = (time.perf_counter() - t0) * 1000  # лише препроцесинг та інференс
    idx = int(probs.argmax())
    classes = state["classes"]
    return {
        "label": classes[idx],
        "confidence": round(float(probs[idx]), 4),
        "probabilities": {c: round(float(p), 4) for c, p in zip(classes, probs)},
        "latency_ms": round(latency_ms, 3),
        "model_version": state["metrics"].get("model_version", "1.0.0"),
    }
