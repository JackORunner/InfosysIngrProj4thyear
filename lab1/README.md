# ЛР №1. Аудіокласифікатор ключових слів у Docker

Google Speech Commands v0.02 (yes / no / up / down) -> лог-Mel-спектрограми -> CNN KWSNet (PyTorch) ->
REST API на FastAPI з вимірюванням latency. Навчання, інференс і тестування виконуються в Docker-контейнері.

```powershell
docker build -t kws-lab1:1.0 .
# навчання в контейнері (датасет завантажується в змонтовану папку і зберігається між запусками)
docker run --rm -v D:/BACKUP/University/IntegrationProj4thyear1stsem/data:/data -v ${PWD}/artifacts:/app/artifacts kws-lab1:1.0 python -m src.train --data-root /data --out /app/artifacts
# точність на тестовому наборі в контейнері
docker run --rm -v D:/BACKUP/University/IntegrationProj4thyear1stsem/data:/data -v ${PWD}/artifacts:/app/artifacts kws-lab1:1.0 python -m src.evaluate --data-root /data
# сервіс
docker run -d --name kws1 -p 8000:8000 -v ${PWD}/artifacts:/app/artifacts kws-lab1:1.0
curl.exe -X POST -F "file=@samples/yes.wav" http://localhost:8000/predict
# latency: клієнт теж у контейнері (мережа хоста контейнера kws1)
docker run --rm --network container:kws1 -v ${PWD}/metrics:/app/metrics kws-lab1:1.0 python scripts/benchmark.py --url http://localhost:8000 --n 100 --warmup 10 --out metrics/latency.json
```

Swagger UI: http://localhost:8000/docs. Датасет: Speech Commands (Warden, 2018), CC BY 4.0.
