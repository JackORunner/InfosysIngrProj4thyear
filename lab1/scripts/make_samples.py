"""Еталонні зразки для перевірки API: по одному .wav на клас з ТЕСТОВОЇ частини (не з навчальної).

python scripts/make_samples.py --data-root ../../data --out samples
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--classes", nargs="+", default=data.DEFAULT_CLASSES)
    ap.add_argument("--out", default="samples")
    ap.add_argument("--index", type=int, default=0, help="який за порядком файл тестової частини брати")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = data.split_files(args.data_root, "testing", args.classes)
    expected = {}
    for ci, cls in enumerate(args.classes):
        files = sorted(p for p, label in items if label == ci)
        src = files[args.index]
        shutil.copyfile(src, out / f"{cls}.wav")
        expected[f"{cls}.wav"] = cls
        print(f"{cls}.wav <- testing/{src.parent.name}/{src.name}")
    (out / "expected.json").write_text(json.dumps(expected, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
