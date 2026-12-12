"""Accuracy моделі на тестовому наборі Speech Commands (офіційний поділ testing_list.txt)."""
import argparse
import json
import os

import torch

from src import data, model as model_lib


def accuracy(net, x, y, batch: int = 512) -> float:
    net.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(x), batch):
            correct += (net(x[i:i + batch]).argmax(1) == y[i:i + batch]).sum().item()
    return 100.0 * correct / max(1, len(x))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Оцінка accuracy на тестовому наборі")
    ap.add_argument("--model", default=os.environ.get("MODEL_PATH", "artifacts/model.pt"))
    ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "data"))
    ap.add_argument("--max-per-class", type=int, default=0)
    ap.add_argument("--out", help="JSON з результатом")
    args = ap.parse_args(argv)
    net, classes = model_lib.load(args.model)
    x, y, _ = data.load_split(args.data_root, "testing", classes, args.max_per_class)
    acc = accuracy(net, x, y)
    res = {"accuracy": round(acc, 2), "n_test": len(y), "classes": classes,
           "model_size_kb": round(os.path.getsize(args.model) / 1024, 2)}
    print(json.dumps(res, ensure_ascii=False))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
