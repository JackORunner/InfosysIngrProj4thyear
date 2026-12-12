# ЛР №2. Контейнеризація ML-сервісу з Docker

Аудіокласифікатор ключових слів (Google Speech Commands v0.02, класи yes / no / up / down):
лог-Mel-спектрограми (40 мел, вікно 30 мс, крок 10 мс) -> легка CNN KWSNet (PyTorch) -> REST API (FastAPI).

## Структура

```
src/data.py       завантаження датасету (офіційний поділ), препроцесинг
src/model.py      архітектура KWSNet, збереження/завантаження
src/train.py      навчання + оцінка -> artifacts/ (model.pt, labels.json, metrics.json)
src/evaluate.py   accuracy на тестовому наборі
src/api.py        FastAPI: /health, /model-info, /predict
scripts/benchmark.py     latency /predict (розігрів + N запитів) -> JSON
scripts/measure.py       холодний старт, RAM, розмір середовища/образу + benchmark -> JSON
scripts/make_samples.py  еталонні .wav з тестової частини -> samples/
Dockerfile         multi-stage: trainer -> runtime (non-root, HEALTHCHECK)
Dockerfile.single  single-stage для порівняння
```

## Запуск (PowerShell, Rancher Desktop з рушієм dockerd/moby)

```powershell
docker build -t kws-api:1.0.0 .
docker run -d --name kws -p 8000:8000 kws-api:1.0.0
docker ps                       # STATUS: (healthy)
curl.exe http://localhost:8000/health
curl.exe http://localhost:8000/model-info
curl.exe -X POST -F "file=@samples/yes.wav" http://localhost:8000/predict
```

Локально без Docker:

```powershell
..\.venv\Scripts\python -m src.train --data-root ..\..\data --out artifacts
..\.venv\Scripts\python -m uvicorn src.api:app --port 8000
```

Датасет: Speech Commands (Warden, 2018), ліцензія CC BY 4.0. У git його немає: завантажує `src/data.py`.
Зразки в `samples/` узято з тестової частини датасету.
