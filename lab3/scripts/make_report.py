"""Зведення метрик запуску в summary.json і Markdown-звіт для Job Summary.

python scripts/make_report.py --metrics metrics/ --model-metrics artifacts/metrics.json --out metrics/report.md
"""
import argparse
import json
import os
from pathlib import Path


def load(path):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="metrics")
    ap.add_argument("--model-metrics", default="artifacts/metrics.json")
    ap.add_argument("--min-accuracy", type=float, default=float(os.environ.get("MIN_ACCURACY", "0") or 0))
    ap.add_argument("--out", default="metrics/report.md")
    args = ap.parse_args(argv)
    m = load(args.model_metrics)
    ver = load(Path(args.metrics) / "verify.json")
    lat = load(Path(args.metrics) / "latency.json")
    summary = {
        "commit": os.environ.get("GITHUB_SHA", "local")[:7],
        "event": os.environ.get("GITHUB_EVENT_NAME", "local"),
        "run_id": os.environ.get("GITHUB_RUN_ID"),
        "epochs": m.get("epochs"),
        "accuracy": m.get("accuracy"),
        "min_accuracy": args.min_accuracy,
        "model_size_kb": m.get("model_size_kb"),
        "latency_ms": lat.get("server_ms"),
        "client_latency_ms": lat.get("client_ms"),
        "golden_samples": {"passed": ver.get("passed"), "total": ver.get("total")},
    }
    (Path(args.metrics) / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                     encoding="utf-8")
    s = lat.get("server_ms") or {}
    c = lat.get("client_ms") or {}
    gate = "так" if (m.get("accuracy") or 0) >= args.min_accuracy else "ні"
    lines = [
        "## ML pipeline report",
        "",
        "| Метрика | Значення |",
        "|---|---|",
        f"| Коміт / подія | {summary['commit']} / {summary['event']} |",
        f"| Епох | {m.get('epochs')} |",
        f"| Accuracy (test), % | {m.get('accuracy')} (поріг {args.min_accuracy}, пройдено: {gate}) |",
        f"| Розмір моделі, КБ | {m.get('model_size_kb')} |",
        f"| Еталонні зразки | {ver.get('passed')}/{ver.get('total')} |",
        f"| Latency сервер mean / p50 / p95, мс | {s.get('mean')} / {s.get('p50')} / {s.get('p95')} |",
        f"| Latency клієнт mean / p95, мс | {c.get('mean')} / {c.get('p95')} |",
        "",
    ]
    for r in ver.get("results", []):
        lines.append(f"- {'✅' if r['ok'] else '❌'} `{r['file']}`: {r['predicted']} ({r['confidence']})")
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
