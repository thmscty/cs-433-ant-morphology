"""Run the notebook 02 detector and OCR on a folder, keeping the original exports intact."""

import argparse
import hashlib
import sys
from importlib.metadata import version
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.finalize_scale import training_rows  # noqa: E402
from src.utils import scale_yolo as y  # noqa: E402


def cache_key(weights, paths):
    """Invalidate resumable OCR readings after detector, code, input or package changes."""
    digest = hashlib.sha256(weights.read_bytes())
    digest.update(Path(y.__file__).read_bytes())
    for package in ("ultralytics", "paddleocr", "onnxruntime"):
        digest.update(version(package).encode())
    for path in paths:
        info = path.stat()
        digest.update(f"{path.resolve()}:{info.st_size}:{info.st_mtime_ns}".encode())
    return digest.hexdigest()[:16]


def export(paths, weights, model, ocr, train, folder):
    """Resume only a matching batch. Reapply the training vocabulary on every run."""
    if not paths or len({p.name for p in paths}) != len(paths):
        raise ValueError("Expected a nonempty list of unique image names")
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / f"scale_raw_{cache_key(weights, paths)}.csv"
    raw = pd.read_csv(cache) if cache.exists() else pd.DataFrame()
    done = set(raw.image) if len(raw) else set()
    todo = [p for p in paths if p.name not in done]
    for i in range(0, len(todo), 100):
        batch = pd.DataFrame([y.extract(p, model, ocr) for p in todo[i : i + 100]])
        raw = pd.concat([raw, batch], ignore_index=True)
        temp = cache.with_suffix(".tmp")
        raw.to_csv(temp, index=False)
        temp.replace(cache)
        print(f"{len(raw)}/{len(paths)}")
    if set(raw.image) != {p.name for p in paths}:
        raise ValueError("Cached readings and input files differ")
    result = y.finalize(raw, *y.legend_rules(train))
    result.to_csv(folder / "calibration.csv", index=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/new_scales")
    parser.add_argument(
        "--weights", type=Path, default=ROOT / "saved/scale_yolov8n/weights/best.pt"
    )
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"Missing trained detector: {args.weights}")
    from ultralytics import YOLO

    paths = sorted(
        p
        for p in args.images.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    train = training_rows(pd.read_csv(ROOT / "data/WL_digitalized_new.csv"))
    scales = export(
        paths, args.weights, YOLO(str(args.weights)), y.load_ocr(), train, args.out_dir
    )
    print(
        f"{(~scales.check).sum()}/{len(scales)} accepted. Saved {args.out_dir / 'calibration.csv'}"
    )


if __name__ == "__main__":
    main()
