"""
Landmark predictions for the mor_dig images that have no WL annotation
(not in data/WL_digitalized.csv), with the 5 cross-validation models.

Every fold model predicts every image. The prediction is the coordinate-wise
median of the 5 fold points; `fold_spread_px` (mean distance of the fold
points to the median point, over both landmarks) measures how much the
models disagree and feeds check D of scripts/flag_outliers.py.

Pixels are converted to mm with data/scale_auto.csv through
src.utils.auto_scale (only accepted, finite, positive scales). Images
without a usable scale get scale_status "no_scale" and no mm values.

Output: outputs/analysis/<out_name>/val_errors.csv in the val_errors.csv
format, with empty true_* / error columns, plus fold points and scale info.

    python scripts/predict_unlabeled.py
    python scripts/flag_outliers.py --model unlabeled_cv_ensemble
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.predict_oof import load_fold_model  # noqa: E402
from src.datasets.ant_landmarks import load_image  # noqa: E402
from src.utils.auto_scale import add_auto_scale, load_scale_table  # noqa: E402

EXT_RE = re.compile(r"\.jpe?g$", flags=re.IGNORECASE)
COORDS = ("x1", "y1", "x2", "y2")

# val_errors.csv columns that need ground truth: left empty here
TRUE_COLUMNS = [
    "true_x1",
    "true_y1",
    "true_x2",
    "true_y2",
    "err_p1_px",
    "err_p2_px",
    "true_wl_px",
    "true_wl_mm",
    "wl_err_mm",
    "abs_wl_err_mm",
    "ape_pct",
    "landmark_err_px",
    "err_p1_rel",
    "err_p2_rel",
    "wl_frac_of_width",
]


def unlabeled_images(mor_dig, annotations):
    """mor_dig image names (no extension) that have no WL annotation."""
    annotated = {EXT_RE.sub("", str(n)) for n in annotations["image"]}
    return [n for n in mor_dig["image"] if EXT_RE.sub("", str(n)) not in annotated]


def left_first(points):
    """(..., 4) [x1, y1, x2, y2] with the left point first, as in the dataset."""
    p = np.array(points, dtype=float)
    swap = (p[..., 0] > p[..., 2]) | (
        (p[..., 0] == p[..., 2]) & (p[..., 1] > p[..., 3])
    )
    p[swap] = p[swap][..., [2, 3, 0, 1]]
    return p


def ensemble(fold_points):
    """
    Combine fold predictions.

    Args:
        fold_points (np.ndarray): (n_folds, n_images, 4) pixel coordinates.
    Returns:
        median (np.ndarray): (n_images, 4) coordinate-wise median point.
        spread (np.ndarray): (n_images,) mean distance of the fold points to
            the median point, averaged over folds and both landmarks.
    """
    fold_points = left_first(fold_points)
    median = np.median(fold_points, axis=0)
    d1 = np.hypot(*(fold_points[..., :2] - median[None, :, :2]).transpose(2, 0, 1))
    d2 = np.hypot(*(fold_points[..., 2:] - median[None, :, 2:]).transpose(2, 0, 1))
    spread = ((d1 + d2) / 2).mean(axis=0)
    return median, spread


def build_table(names, sizes, fold_points, scales, run_names):
    """val_errors.csv-format table (empty ground truth) plus fold columns."""
    w, h = sizes[:, 0], sizes[:, 1]
    median, spread = ensemble(fold_points)

    df = pd.DataFrame({"image": names, "width": w, "height": h, "aspect": w / h})
    for i, c in enumerate(COORDS):
        df[f"pred_{c}"] = median[:, i]
    df = add_auto_scale(df.assign(true_wl_mm=np.nan), scales)
    df["scale_status"] = np.where(
        df["auto_scale_status"] == "accepted", "accepted", "no_scale"
    )
    df["px_per_mm"] = df["auto_px_per_mm"]
    df["pred_wl_px"] = np.hypot(
        median[:, 2] - median[:, 0], median[:, 3] - median[:, 1]
    )
    df["pred_wl_mm"] = df["pred_wl_px"] / df["px_per_mm"]
    for col in TRUE_COLUMNS:
        df[col] = np.nan
    df["fold_spread_px"] = spread
    df["fold_spread_rel"] = spread / np.hypot(w, h)
    ordered = left_first(fold_points)
    for k, run in enumerate(run_names):
        for i, c in enumerate(COORDS):
            df[f"fold{k}_{c}"] = ordered[k, :, i]

    first = [
        "image",
        "width",
        "height",
        "aspect",
        "px_per_mm",
        "true_x1",
        "true_y1",
        "true_x2",
        "true_y2",
        "pred_x1",
        "pred_y1",
        "pred_x2",
        "pred_y2",
        "err_p1_px",
        "err_p2_px",
        "true_wl_px",
        "true_wl_mm",
        "pred_wl_mm",
        "wl_err_mm",
        "abs_wl_err_mm",
        "ape_pct",
        "landmark_err_px",
        "err_p1_rel",
        "err_p2_rel",
        "wl_frac_of_width",
    ]
    rest = [
        "pred_wl_px",
        "scale_status",
        "auto_scale_status",
        "fold_spread_px",
        "fold_spread_rel",
    ]
    folds = [c for c in df.columns if c.startswith("fold") and c[4].isdigit()]
    return df[first + rest + folds]


@torch.no_grad()
def predict(names, images_dir, run_dirs, device, batch_size):
    """Pixel predictions of every fold model: (n_folds, n_images, 4), sizes."""
    cfg = OmegaConf.load(run_dirs[0] / "config.yaml")
    img_size = int(cfg.img_size)
    normalize = instantiate(cfg.transforms.instance_transforms.inference)["image"]
    for run_dir in run_dirs[1:]:
        other = OmegaConf.load(run_dir / "config.yaml")
        if int(other.img_size) != img_size:
            raise ValueError("fold models use different input sizes")
    models = [load_fold_model(run_dir, device)[0] for run_dir in run_dirs]

    sizes = np.empty((len(names), 2))
    preds = np.empty((len(models), len(names), 4))
    for start in range(0, len(names), batch_size):
        batch = names[start : start + batch_size]
        images = []
        for j, name in enumerate(batch):
            path = images_dir / name
            with Image.open(path) as img:  # header only
                sizes[start + j] = img.size
            images.append(normalize(load_image(path, img_size)))
        images = torch.stack(images).to(device)
        for k, model in enumerate(models):
            preds[k, start : start + len(batch)] = (
                model(image=images)["pred_landmarks"].cpu().numpy()
            )
        if (start // batch_size) % 20 == 0:
            print(f"  {start + len(batch)} / {len(names)}", flush=True)
    scale = np.concatenate([sizes, sizes], axis=1)[None]  # (1, n, 4): w h w h
    return preds * scale, sizes


def main(args):
    device = args.device
    if device == "auto":
        device = (
            "mps"
            if torch.backends.mps.is_available()
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )

    run_dirs = sorted((ROOT / "saved").glob(f"{args.runs}_f[0-9]*"))
    if not run_dirs:
        raise FileNotFoundError(f"no saved/{args.runs}_f<k> runs")
    images_dir = ROOT / args.images_dir

    mor_dig = pd.read_csv(ROOT / args.mor_dig)
    annotations = pd.read_csv(ROOT / args.annotations)
    stems = unlabeled_images(mor_dig, annotations)
    names = [f"{s}.jpg" for s in stems]
    missing = [n for n in names if not (images_dir / n).exists()]
    names = [n for n in names if (images_dir / n).exists()]
    print(
        f"{len(stems)} mor_dig images without annotation; "
        f"{len(missing)} image files missing; predicting {len(names)} "
        f"with {len(run_dirs)} models on {device}"
    )
    if args.limit:
        names = names[: args.limit]

    fold_points, sizes = predict(names, images_dir, run_dirs, device, args.batch_size)
    scales = load_scale_table(ROOT / args.scales)
    df = build_table(names, sizes, fold_points, scales, [d.name for d in run_dirs])

    out_dir = ROOT / "outputs" / "analysis" / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "val_errors.csv", index=False)

    print(
        f"\nscale_status: {df['scale_status'].value_counts().to_dict()} "
        f"(auto_scale_status: {df['auto_scale_status'].value_counts().to_dict()})"
    )
    q = df["fold_spread_px"].quantile([0.5, 0.9, 0.99])
    print(
        f"fold_spread_px: median {q[0.5]:.1f}, 90th pct {q[0.9]:.1f}, "
        f"99th pct {q[0.99]:.1f}, max {df['fold_spread_px'].max():.1f}"
    )
    print(f"Saved {(out_dir / 'val_errors.csv').relative_to(ROOT)} ({len(df)} images)")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--runs",
        default="cv_resnet34_s1",
        help="prefix of saved/<runs>_f<k> fold directories",
    )
    parser.add_argument("--out-name", default="unlabeled_cv_ensemble")
    parser.add_argument("--mor-dig", default="data/mor_dig.csv")
    parser.add_argument("--annotations", default="data/WL_digitalized.csv")
    parser.add_argument("--scales", default="data/scale_auto.csv")
    parser.add_argument("--images-dir", default="data/images/original")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="debug: first N images")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
