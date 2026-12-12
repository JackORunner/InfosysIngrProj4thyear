"""Навчання KWSNet: training -> вибір найкращої епохи за validation -> одна оцінка на testing.

Результат у --out: model.pt (ваги + класи), labels.json, metrics.json.
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src import data, model as model_lib
from src.evaluate import accuracy


def main(argv=None):
    ap = argparse.ArgumentParser(description="Навчання аудіокласифікатора ключових слів")
    ap.add_argument("--classes", nargs="+", default=data.DEFAULT_CLASSES)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--max-per-class", type=int, default=0, help="обмеження вибірки на клас (0 = усі файли)")
    ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "data"))
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--version", default=os.environ.get("MODEL_VERSION", "1.0.0"))
    args = ap.parse_args(argv)

    data.seed_everything(args.seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print(f"Класи: {args.classes}; завантаження і препроцесинг...", flush=True)
    x_tr, y_tr, _ = data.load_split(args.data_root, "training", args.classes, args.max_per_class, args.seed)
    x_va, y_va, _ = data.load_split(args.data_root, "validation", args.classes,
                                    args.max_per_class // 4 if args.max_per_class else 0, args.seed)
    print(f"training: {len(y_tr)}, validation: {len(y_va)} прикладів, "
          f"препроцесинг {time.perf_counter() - t0:.1f} с", flush=True)

    mean, std = data.normalize_stats(x_tr)
    net = model_lib.KWSNet(len(args.classes), mean, std)
    print(f"Модель: {model_lib.ARCHITECTURE}; параметрів: {model_lib.count_params(net)}", flush=True)
    gen = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=args.batch_size, shuffle=True, generator=gen)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    loss_fn = nn.CrossEntropyLoss()

    best_acc, best_state, history = -1.0, None, []
    for epoch in range(1, args.epochs + 1):
        net.train()
        total, n = 0.0, 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(net(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
            n += len(yb)
        sched.step()
        val_acc = accuracy(net, x_va, y_va)
        history.append({"epoch": epoch, "loss": round(total / n, 4), "val_accuracy": round(val_acc, 2)})
        print(f"epoch {epoch:2d}/{args.epochs}  loss {total / n:.4f}  val_acc {val_acc:.2f}%", flush=True)
        if val_acc > best_acc:
            best_acc, best_state = val_acc, {k: v.clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    del x_tr, y_tr
    x_te, y_te, _ = data.load_split(args.data_root, "testing", args.classes,
                                    args.max_per_class // 4 if args.max_per_class else 0, args.seed)
    test_acc = accuracy(net, x_te, y_te)  # тестовий набір використано один раз
    model_lib.save(net, out / "model.pt", args.classes)
    (out / "labels.json").write_text(json.dumps(args.classes), encoding="utf-8")
    metrics = {
        "dataset": "Google Speech Commands v0.02",
        "classes": args.classes,
        "architecture": model_lib.ARCHITECTURE,
        "params": model_lib.count_params(net),
        "accuracy": round(test_acc, 2),
        "val_accuracy": round(best_acc, 2),
        "model_size_kb": round(os.path.getsize(out / "model.pt") / 1024, 2),
        "epochs": args.epochs,
        "seed": args.seed,
        "n_train": int(len(loader.dataset)), "n_val": int(len(y_va)), "n_test": int(len(y_te)),
        "train_time_s": round(time.perf_counter() - t0, 1),
        "model_version": args.version,
        "history": history,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"test accuracy: {test_acc:.2f}% ({len(y_te)} прикладів); модель {metrics['model_size_kb']} КБ -> {out}",
          flush=True)


if __name__ == "__main__":
    main()
