"""
Out-of-fold (OOF) predictions of the k-fold cross-validation runs.

Each fold checkpoint saved/<prefix>_f<k>/model_best.pth predicts only the
images that were its own validation fold, so every image of the train+val
pool gets exactly one prediction from a model that never saw it. The fixed
test part never enters any fold and is NOT predicted.

The fold split is rebuilt from the run's config.yaml (split, split_seed,
min_wl_px, cv_folds, cv_fold) with `cv_fold_ids` copied from the code the
folds were trained with (saved/<run>/git_diff.patch). Fold sizes are checked
against the training log, and per-fold metrics are printed next to the best
values logged during training.

Output: outputs/analysis/<out_name>/val_errors.csv (same columns as the
per-model error analysis), usable by scripts/flag_outliers.py.

    python scripts/predict_oof.py --runs cv_resnet34_s1 --out-name cv_resnet34_oof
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.datasets.ant_landmarks import (  # noqa: E402
    AntLandmarkDataset,
    load_annotations,
)


def cv_fold_ids(values, n_folds, seed):
    """
    Copied verbatim from the code the CV folds were trained with.

    Deterministic fold assignment stratified by `values` (here WL in mm).
    Items are sorted by value and cut into consecutive blocks of n_folds;
    inside each block the folds are assigned in a seeded random order.
    """
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    order = np.argsort(values, kind="stable")
    fold_ids = np.empty(len(values), dtype=int)
    for start in range(0, len(values), n_folds):
        block = order[start : start + n_folds]
        fold_ids[block] = rng.permutation(n_folds)[: len(block)]
    return fold_ids


def fold_records(ds_cfg, fold):
    """Validation records of `fold`, rebuilt exactly as during training."""
    records, _ = load_annotations(
        ROOT / ds_cfg.annotations_path, ROOT / ds_cfg.images_dir, ds_cfg.min_wl_px
    )
    split = list(ds_cfg.split)
    order = np.random.default_rng(ds_cfg.split_seed).permutation(len(records))
    n_train = int(round(split[0] * len(records)))
    n_val = int(round(split[1] * len(records)))
    pool = [records[i] for i in order[: n_train + n_val]]  # train + val, no test
    ids = cv_fold_ids(
        [r["wl_mm"] for r in pool], int(ds_cfg.cv_folds), ds_cfg.split_seed
    )
    return [r for r, f in zip(pool, ids) if f == fold]


def logged_fold_size(log_path):
    match = re.search(
        r"AntLandmarkDataset\[val\] \[cv fold \d+/\d+\]: (\d+) images",
        log_path.read_text(),
    )
    return int(match.group(1)) if match else None


def logged_best(checkpoint):
    return float(checkpoint["monitor_best"])


def load_fold_model(run_dir, device):
    """Model of a saved run with its best weights, in eval mode on `device`."""
    cfg = OmegaConf.load(run_dir / "config.yaml")
    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    model_cfg["pretrained"] = False  # weights come from the checkpoint
    model = instantiate(model_cfg)
    checkpoint = torch.load(
        run_dir / "model_best.pth", map_location="cpu", weights_only=False
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint


@torch.no_grad()
def predict_fold(run_dir, device, batch_size):
    cfg = OmegaConf.load(run_dir / "config.yaml")
    ds_cfg = cfg.datasets.val
    fold = int(ds_cfg.cv_fold)
    records = fold_records(ds_cfg, fold)

    n_logged = logged_fold_size(run_dir / "info.log")
    if n_logged is not None and n_logged != len(records):
        raise RuntimeError(
            f"{run_dir.name}: rebuilt fold has {len(records)} images, log says {n_logged}"
        )

    # reuse the dataset's image loading / resizing; only the index is replaced
    dataset = AntLandmarkDataset(
        part="val",
        annotations_path=ds_cfg.annotations_path,
        images_dir=ds_cfg.images_dir,
        img_size=int(cfg.img_size),
        split=list(ds_cfg.split),
        split_seed=ds_cfg.split_seed,
        min_wl_px=ds_cfg.min_wl_px,
        instance_transforms=instantiate(cfg.transforms.instance_transforms.inference),
    )
    dataset._index = records

    model, checkpoint = load_fold_model(run_dir, device)

    preds = []
    for start in range(0, len(dataset), batch_size):
        items = [
            dataset[i] for i in range(start, min(start + batch_size, len(dataset)))
        ]
        image = torch.stack([it["image"] for it in items]).to(device)
        preds.append(model(image=image)["pred_landmarks"].cpu().numpy())
    preds = np.concatenate(preds)
    return records, preds, fold, logged_best(checkpoint)


def error_table(records, preds):
    """Same columns as outputs/analysis/<model>/val_errors.csv."""
    w = np.array([r["width"] for r in records], dtype=float)
    h = np.array([r["height"] for r in records], dtype=float)
    true = np.array([r["landmarks_px"] for r in records], dtype=float)
    pred = preds * np.stack([w, h, w, h], axis=1)
    px_per_mm = np.array([r["px_per_mm"] for r in records], dtype=float)
    diag = np.hypot(w, h)

    err_p1 = np.hypot(*(pred[:, :2] - true[:, :2]).T)
    err_p2 = np.hypot(*(pred[:, 2:] - true[:, 2:]).T)
    true_wl_px = np.hypot(true[:, 2] - true[:, 0], true[:, 3] - true[:, 1])
    pred_wl_px = np.hypot(pred[:, 2] - pred[:, 0], pred[:, 3] - pred[:, 1])
    true_wl_mm = np.array([r["wl_mm"] for r in records], dtype=float)
    pred_wl_mm = pred_wl_px / px_per_mm
    wl_err = pred_wl_mm - true_wl_mm

    df = pd.DataFrame(
        {
            "image": [r["image_name"] for r in records],
            "width": w,
            "height": h,
            "aspect": w / h,
            "px_per_mm": px_per_mm,
        }
    )
    for i, name in enumerate(["x1", "y1", "x2", "y2"]):
        df[f"true_{name}"] = true[:, i]
    for i, name in enumerate(["x1", "y1", "x2", "y2"]):
        df[f"pred_{name}"] = pred[:, i]
    df["err_p1_px"] = err_p1
    df["err_p2_px"] = err_p2
    df["true_wl_px"] = true_wl_px
    df["true_wl_mm"] = true_wl_mm
    df["pred_wl_mm"] = pred_wl_mm
    df["wl_err_mm"] = wl_err
    df["abs_wl_err_mm"] = np.abs(wl_err)
    df["ape_pct"] = np.abs(wl_err) / true_wl_mm * 100
    df["landmark_err_px"] = (err_p1 + err_p2) / 2
    df["err_p1_rel"] = err_p1 / diag
    df["err_p2_rel"] = err_p2 / diag
    df["wl_frac_of_width"] = true_wl_px / w
    return df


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

    tables = []
    print(
        "| fold | n | WL_MAE_mm | WL_MAPE | landmark_err_px | logged best val_WL_MAE_mm |"
    )
    print("|---|---|---|---|---|---|")
    for run_dir in run_dirs:
        records, preds, fold, best = predict_fold(run_dir, device, args.batch_size)
        df = error_table(records, preds)
        df.insert(1, "fold", fold)
        tables.append(df)
        print(
            f"| {fold} | {len(df)} | {df['abs_wl_err_mm'].mean():.4f} | "
            f"{df['ape_pct'].mean():.2f}% | {df['landmark_err_px'].mean():.1f} | "
            f"{best:.4f} |"
        )

    oof = pd.concat(tables, ignore_index=True)
    if oof["image"].duplicated().any():
        raise RuntimeError("an image was predicted by more than one fold")
    print(
        f"| all (OOF) | {len(oof)} | {oof['abs_wl_err_mm'].mean():.4f} | "
        f"{oof['ape_pct'].mean():.2f}% | {oof['landmark_err_px'].mean():.1f} | |"
    )

    out_dir = ROOT / "outputs" / "analysis" / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    oof.to_csv(out_dir / "val_errors.csv", index=False)
    print(
        f"\nSaved {(out_dir / 'val_errors.csv').relative_to(ROOT)} "
        f"({len(oof)} images; the fixed test part is not predicted)"
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--runs",
        default="cv_resnet34_s1",
        help="prefix of saved/<runs>_f<k> fold directories",
    )
    parser.add_argument("--out-name", default="cv_resnet34_oof")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
