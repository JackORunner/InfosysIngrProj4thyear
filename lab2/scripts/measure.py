"""Виміри середовища (п. 2.8): холодний старт, latency (benchmark), RAM, розмір образу/середовища.

Локально (venv, без Docker):
    python scripts/measure.py --mode local --label local --out metrics/env_local.json
У контейнері:
    python scripts/measure.py --mode docker --image kws-api:1.0.0 --label docker-multi --out metrics/env_multi.json
Холодний старт = час від запуску процесу/`docker run` до першої успішної відповіді /health.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark  # noqa: E402


def wait_health(url, timeout=120):
    t_end = time.perf_counter() + timeout
    while time.perf_counter() < t_end:
        try:
            if requests.get(f"{url}/health", timeout=1).status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(0.05)
    return False


def dir_size_mb(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total / 2**20


def to_mb(text):
    m = re.match(r"([\d.]+)\s*([KMG]i?B)", text.strip())
    if not m:
        return None
    k = {"KiB": 1 / 1024, "KB": 1 / 1024, "MiB": 1, "MB": 1, "GiB": 1024, "GB": 1024}[m.group(2)]
    return round(float(m.group(1)) * k, 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["local", "docker"], required=True)
    ap.add_argument("--image", default="kws-api:1.0.0")
    ap.add_argument("--name", default="kws-measure")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--venv", default="../.venv")
    ap.add_argument("--model", default="artifacts/model.pt")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    url = f"http://localhost:{args.port}"
    res = {"label": args.label, "mode": args.mode}
    proc = None
    t0 = time.perf_counter()
    if args.mode == "local":
        env = dict(os.environ, MODEL_PATH=args.model, LOG_LEVEL="WARNING")
        proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.api:app", "--port", str(args.port)], env=env)
    else:
        subprocess.run(["docker", "rm", "-f", args.name], capture_output=True)
        subprocess.run(["docker", "run", "-d", "--name", args.name, "-p", f"{args.port}:8000", args.image],
                       check=True, capture_output=True)
    try:
        if not wait_health(url):
            raise SystemExit("сервіс не відповів на /health за 120 с")
        res["cold_start_s"] = round(time.perf_counter() - t0, 2)
        res["model_info"] = requests.get(f"{url}/model-info", timeout=5).json()
        bench = benchmark.main(["--url", url, "--n", str(args.n), "--warmup", str(args.warmup),
                                "--label", args.label]) or {}
        res.update(bench)
        if args.mode == "local":
            import psutil
            p = psutil.Process(proc.pid)
            rss = p.memory_info().rss + sum(c.memory_info().rss for c in p.children(recursive=True))
            res["ram_mb"] = round(rss / 2**20, 1)
            venv_mb = dir_size_mb(args.venv)
            res["env_size_mb"] = round(venv_mb + os.path.getsize(args.model) / 2**20, 1)
        else:
            out = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", args.name],
                                 capture_output=True, text=True).stdout
            res["ram_mb"] = to_mb(out.split("/")[0])
            size = subprocess.run(["docker", "image", "inspect", "--format", "{{.Size}}", args.image],
                                  capture_output=True, text=True).stdout.strip()
            res["image_size_mb"] = round(int(size) / 2**20, 1) if size.isdigit() else None
            res["env_size_mb"] = res["image_size_mb"]
    finally:
        if proc:
            proc.terminate()
            proc.wait(10)
        else:
            subprocess.run(["docker", "rm", "-f", args.name], capture_output=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {args.out}: cold start {res['cold_start_s']} с, RAM {res.get('ram_mb')} МБ, "
          f"server p95 {res['server_ms']['p95']} мс, client p95 {res['client_ms']['p95']} мс")


if __name__ == "__main__":
    main()
