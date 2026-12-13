"""Validate the 18 training runs and export their validation scores for notebook 10."""

from itertools import product

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from scripts.results import analysis

REFERENCE = "final804_heatmap_augmented"
GRID = set(product([0.0001, 0.0003, 0.001], [1, 2, 3], [0.00001, 0.0001]))
PARAMETERS = ["Learning rate", "σ", "Weight decay"]
OUTPUT = analysis.DATA / "heatmap_grid.csv"


def trial_config(folder):
    """Separate the three search parameters from settings shared with the reference."""
    cfg = OmegaConf.to_container(OmegaConf.load(folder / "config.yaml"), resolve=True)
    if set(cfg["datasets"]) != {"train", "val"}:
        raise ValueError(f"{folder.name} must use training and validation only")
    cfg.pop("writer")
    lr = cfg["optimizer"].pop("lr")
    sigma = cfg["loss_function"].pop("sigma")
    decay = cfg["optimizer"].pop("weight_decay")
    return (lr, sigma, decay), cfg


def validate_grid(table):
    points = set(table[PARAMETERS].itertuples(index=False, name=None))
    if len(table) != len(GRID) or points != GRID or not table.index.is_unique:
        raise ValueError("Expected exactly one completed run per grid point")
    if tuple(table.loc[REFERENCE, PARAMETERS]) != (0.0003, 2, 0.0001):
        raise ValueError("The original training parameters have changed")
    if not np.isfinite(table.to_numpy(dtype=float)).all():
        raise ValueError("The grid contains missing or non-finite values")


def sensitivity(errors):
    """Compare fixed checkpoints. Neither check repeats training or selection."""
    reduced = (errors.sum() - errors) / (len(errors) - 1)
    rows = {}
    for name, values in errors.items():
        low, high = analysis.bootstrap_ci(values - errors[REFERENCE])
        rows[name] = {
            "Δ MAE low": low,
            "Δ MAE high": high,
            "First after omitting one photo": reduced[name]
            .eq(reduced.min(axis=1))
            .sum(),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def collect_grid(truth):
    """Pair all validation photographs by name, using their manual scales."""
    baseline = analysis.run_dir("heatmap_augmented")
    _, common = trial_config(baseline)
    rows = {}
    per_image = {}
    for folder in [baseline, *sorted(baseline.parent.glob("grid804_lr*"))]:
        point, config = trial_config(folder)
        if config != common or not (folder / "TRAINED").is_file():
            raise ValueError(f"Inconsistent or incomplete run: {folder.name}")
        pred = analysis.read_export(folder.name)
        scores, residuals = analysis.validation_scores(
            {"heatmap_augmented": pred}, truth
        )
        errors = residuals.heatmap_augmented.abs()
        per_image[folder.name] = errors
        history, _ = analysis.read_history(folder)
        # The trainer keeps the last checkpoint in case of an exact tie.
        best = history.val_WL_MAE_mm.iloc[::-1].idxmin()
        rows[folder.name] = {
            **dict(zip(PARAMETERS, point)),
            "Epochs": len(history),
            "Best epoch": best,
            **scores.loc[
                "heatmap_augmented", ["MAE (mm)", "MAPE (%)", "Endpoint (px)"]
            ].to_dict(),
            "Improved": errors.lt(per_image[REFERENCE]).sum(),
            "Tied": errors.eq(per_image[REFERENCE]).sum(),
        }
    grid = pd.DataFrame.from_dict(rows, orient="index").rename_axis("Run")
    validate_grid(grid)
    return grid.join(sensitivity(pd.DataFrame(per_image))).sort_values("MAE (mm)")


def load_grid(reference_mae):
    """Read the small archive without requiring all 18 checkpoints."""
    table = pd.read_csv(OUTPUT, index_col="Run")
    validate_grid(table)
    np.testing.assert_allclose(table.at[REFERENCE, "MAE (mm)"], reference_mae)
    table["Δ MAE (mm)"] = table["MAE (mm)"] - reference_mae
    return table.sort_values("MAE (mm)")


if __name__ == "__main__":
    validation = analysis.AntLandmarkDataset(
        "val", annotations_path=analysis.ANNOTATIONS
    )
    grid = collect_grid(analysis.annotations(validation))
    grid.to_csv(OUTPUT)
    print(grid.round(5).to_string())
