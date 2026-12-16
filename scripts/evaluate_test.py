"""
Paired test evaluation of two fixed-split checkpoints.

Both models are rebuilt from their saved config.yaml (any architecture) and
predict the fixed test part (split 70/15/15, split_seed 42: 74 original or 120 expanded images). The
test dataset is built from the run's val dataset config with part="test",
because training runs use '~datasets.test' and do not store a test config.

Writes to outputs/analysis/<out_name>/:
    test_errors_<run>.csv  per-image errors (val_errors.csv columns)
    summary.csv            WL_MAE_mm, WL_MAPE, landmark_err_px per model
    paired.csv             per-image difference (model B - model A), mean
                           and bootstrap 95% CI, images where B is better
    summary.md             the two tables in markdown

Earlier experiments used test photographs before the validation grid.
The overwrite guard protects existing outputs from accidental replacement.

    python scripts/evaluate_test.py --run-a landmarks_resnet34_s1 --run-b landmarks_heatmap_s1
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.predict_oof import error_table, load_fold_model  # noqa: E402
from src.datasets.ant_landmarks import AntLandmarkDataset  # noqa: E402

METRICS = {  # summary name -> per-image column of error_table
    "WL_MAE_mm": "abs_wl_err_mm",
    "WL_MAPE": "ape_pct",
    "landmark_err_px": "landmark_err_px",
}


def test_dataset(cfg):
    """Fixed test part with the run's split and inference transforms."""
    ds_cfg = cfg.datasets.val
    if ds_cfg.get("n_folds", ds_cfg.get("cv_folds")) is not None:
        raise ValueError("expected a fixed-split run, got a cross-validation fold")
    # The final recipe leaves the image path and split settings to the dataset.
    options = {
        key: ds_cfg[key]
        for key in (
            "annotations_path",
            "images_dir",
            "split",
            "split_seed",
            "min_wl_px",
        )
        if key in ds_cfg
    }
    return AntLandmarkDataset(
        part="test",
        img_size=int(cfg.img_size),
        instance_transforms=instantiate(cfg.transforms.instance_transforms.inference),
        **options,
    )


@torch.no_grad()
def predict_test(run_dir, device, batch_size):
    cfg = OmegaConf.load(run_dir / "config.yaml")
    dataset = test_dataset(cfg)
    model, _ = load_fold_model(run_dir, device)
    preds = []
    for start in range(0, len(dataset), batch_size):
        items = [
            dataset[i] for i in range(start, min(start + batch_size, len(dataset)))
        ]
        image = torch.stack([it["image"] for it in items]).to(device)
        preds.append(model(image=image)["pred_landmarks"].cpu().numpy())
    return error_table(dataset._index, np.concatenate(preds))


def bootstrap_ci(diff, n_boot=10_000, seed=0, level=0.95):
    """Percentile bootstrap CI of the mean of paired differences."""
    diff = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    alpha = (1 - level) / 2
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))


def summarize(tables):
    """{run: per-image table} -> one row of metrics per run."""
    return pd.DataFrame(
        {
            run: {"n": len(df), **{m: df[c].mean() for m, c in METRICS.items()}}
            for run, df in tables.items()
        }
    ).T


def paired(table_a, table_b, n_boot=10_000, seed=0):
    """Per-image difference B - A of each metric, on the same images."""
    merged = table_a.merge(
        table_b, on="image", suffixes=("_a", "_b"), validate="one_to_one"
    )
    if len(merged) != len(table_a) or len(merged) != len(table_b):
        raise ValueError("the two models were not evaluated on the same images")
    rows = {}
    for m, c in METRICS.items():
        diff = merged[f"{c}_b"] - merged[f"{c}_a"]
        low, high = bootstrap_ci(diff, n_boot=n_boot, seed=seed)
        rows[m] = {
            "mean_a": merged[f"{c}_a"].mean(),
            "mean_b": merged[f"{c}_b"].mean(),
            "mean_diff_b_minus_a": diff.mean(),
            "ci95_low": low,
            "ci95_high": high,
            "n_b_better": int((diff < 0).sum()),
            "n_a_better": int((diff > 0).sum()),
            "n": len(diff),
        }
    return pd.DataFrame(rows).T


def markdown_table(df, index_name=""):
    """DataFrame -> markdown table (floats with 4 decimals, ints as is)."""

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return f"{v:.0f}" if float(v).is_integer() and abs(v) >= 1 else f"{v:.4f}"
        return str(v)

    lines = [
        "| " + " | ".join([index_name, *map(str, df.columns)]) + " |",
        "|" + "---|" * (len(df.columns) + 1),
    ]
    for name, row in df.iterrows():
        lines.append("| " + " | ".join([str(name), *map(fmt, row)]) + " |")
    return "\n".join(lines)


def main(args):
    device = args.device
    if device == "auto":
        device = (
            "mps"
            if torch.backends.mps.is_available()
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
    out_dir = ROOT / "outputs" / "analysis" / args.out_name
    if (out_dir / "summary.csv").exists() and not args.force:
        raise FileExistsError(
            f"{out_dir.relative_to(ROOT)} already has test results. "
            "Use --force to replace them."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = {}
    for run in (args.run_a, args.run_b):
        df = predict_test(ROOT / "saved" / run, device, args.batch_size)
        df.to_csv(out_dir / f"test_errors_{run}.csv", index=False)
        tables[run] = df

    summary = summarize(tables)
    comparison = paired(tables[args.run_a], tables[args.run_b], seed=args.seed)
    summary.to_csv(out_dir / "summary.csv", index_label="run")
    comparison.to_csv(out_dir / "paired.csv", index_label="metric")

    text = (
        f"# Fixed-split test evaluation ({len(tables[args.run_a])} images)\n\n"
        f"{markdown_table(summary, 'run')}\n\n"
        f"Paired difference {args.run_b} - {args.run_a} (negative = "
        f"{args.run_b} better), percentile bootstrap 95% CI, "
        f"10,000 resamples of images, seed {args.seed}:\n\n"
        f"{markdown_table(comparison, 'metric')}\n"
    )
    (out_dir / "summary.md").write_text(text)
    print(text)
    print(f"Saved to {out_dir.relative_to(ROOT)}/")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-a", default="landmarks_resnet34_s1", help="baseline")
    parser.add_argument("--run-b", default="landmarks_heatmap_s1", help="candidate")
    parser.add_argument("--out-name", default="test_final")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
