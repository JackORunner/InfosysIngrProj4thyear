# ЛР №3. CI/CD ML-сервісу в GitHub Actions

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
scripts/verify_model.py  перевірка на еталонних зразках samples/expected.json -> verify.json
scripts/make_report.py   summary.json і Markdown-звіт для Job Summary
scripts/make_samples.py  еталонні .wav з тестової частини -> samples/
Dockerfile         цілі trainer (навчання під час docker run) і runtime (модель з artifacts/)
../.github/workflows/ml-pipeline.yml   lint -> train -> verify -> build-push (GHCR)
```

## Локальна перевірка кроків пайплайна (PowerShell)

```powershell
docker build --target trainer -t kws-trainer:local .
docker run --rm -v ${PWD}/artifacts:/artifacts -v D:/BACKUP/University/IntegrationProj4thyear1stsem/data:/data kws-trainer:local --epochs 10
docker build --target runtime -t kws-api:local .
docker run -d --name kws -p 8000:8000 kws-api:local
..\.venv\Scripts\python scripts/verify_model.py --url http://localhost:8000 --expected samples/expected.json --out metrics/verify.json
```

Образ сервісу: `ghcr.io/jackorunner/infosysingrproj4thyear/kws-api:latest` (теги `sha-<commit>` і `latest`).

Датасет: Speech Commands (Warden, 2018), ліцензія CC BY 4.0. У git його немає: завантажує `src/data.py`.
Зразки в `samples/` узято з тестової частини датасету.

Pull request перевіряється скороченим навчанням (3 епохи, 1500 записів на клас, поріг accuracy 70%).
