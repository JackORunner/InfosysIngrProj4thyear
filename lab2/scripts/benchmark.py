"""Вимірювання latency /predict: розігрів, потім N запитів; серверна (latency_ms) і клієнтська затримка.

python scripts/benchmark.py --url http://localhost:8000 --n 100 --warmup 10 --out metrics/latency_docker.json
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import requests


def stats(values):
    s = sorted(values)

    def pct(p):
        k = (len(s) - 1) * p / 100
        lo, hi = int(k), min(int(k) + 1, len(s) - 1)
        return s[lo] + (s[hi] - s[lo]) * (k - lo)
    return {"mean": round(statistics.fmean(s), 3), "p50": round(pct(50), 3), "p95": round(pct(95), 3),
            "min": round(s[0], 3), "max": round(s[-1], 3)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--samples", default="samples", help="папка з .wav, запити йдуть по колу")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--label", default="", help="мітка середовища у JSON (local, docker-multi, ...)")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    files = sorted(Path(args.samples).glob("*.wav"))
    if not files:
        raise SystemExit(f"немає .wav у {args.samples}")
    payloads = [(f.name, f.read_bytes()) for f in files]
    session = requests.Session()
    server, client = [], []
    for i in range(args.warmup + args.n):
        name, body = payloads[i % len(payloads)]
        t0 = time.perf_counter()
        r = session.post(f"{args.url}/predict", files={"file": (name, body, "audio/wav")}, timeout=30)
        dt = (time.perf_counter() - t0) * 1000
        r.raise_for_status()
        if i >= args.warmup:
            server.append(r.json()["latency_ms"])
            client.append(dt)
    res = {"label": args.label, "url": args.url, "n": args.n, "warmup": args.warmup,
           "server_ms": stats(server), "client_ms": stats(client)}
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    main()
