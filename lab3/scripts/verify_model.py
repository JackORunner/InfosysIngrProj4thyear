"""Перевірка сервісу на еталонних зразках: кожен .wav з expected.json -> /predict -> порівняння класу.

python scripts/verify_model.py --url http://localhost:8000 --expected samples/expected.json --out metrics/verify.json
Код виходу 1, якщо хоча б один зразок розпізнано неправильно.
"""
import argparse
import json
import sys
from pathlib import Path

import requests


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--expected", default="samples/expected.json")
    ap.add_argument("--out", default="metrics/verify.json")
    args = ap.parse_args(argv)
    expected = json.loads(Path(args.expected).read_text(encoding="utf-8"))
    folder = Path(args.expected).parent
    results = []
    for name, label in expected.items():
        r = requests.post(f"{args.url}/predict", files={"file": (name, (folder / name).read_bytes(), "audio/wav")},
                          timeout=30)
        r.raise_for_status()
        body = r.json()
        ok = body["label"] == label
        results.append({"file": name, "expected": label, "predicted": body["label"],
                        "confidence": body["confidence"], "ok": ok})
        print(f"{'OK  ' if ok else 'FAIL'} {name}: очікувано {label}, отримано {body['label']} "
              f"({body['confidence']:.3f})")
    passed = sum(r["ok"] for r in results)
    res = {"passed": passed, "total": len(results), "results": results}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"еталонні зразки: {passed}/{len(results)}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
