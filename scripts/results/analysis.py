"""Paired comparisons for the fixed splits used in notebook 10."""

import re

import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from mean_landmark_baseline import fit_mean_landmarks
from scripts import flag_new_images as qc
from scripts.evaluate_test import bootstrap_ci, predict_test
from scripts.predict_oof import error_table
from src.datasets.ant_landmarks import AntLandmarkDataset
from src.metrics.wl_metrics import landmarks_to_px, predicted_wl_mm
from src.utils.io_utils import ROOT_PATH

DATA = ROOT_PATH / "data"
PHOTOS = DATA / "images/original"
ANNOTATIONS = DATA / "WL_digitalized_new.csv"
XY = [f"pred_{c}" for c in qc.COORDS]
MODELS = {
    "mean": "Mean landmarks",
    "linear": "ResNet-34 linear",
    "wl005": "ResNet-34 linear + WL loss",
    "augmented": "ResNet-34 MLP + geometry",
    "efficientnet": "EfficientNet-B0 linear",
    "efficientnet_augmented": "EfficientNet-B0 MLP + geometry",
    "heatmap": "ResNet-34 heatmap",
    "heatmap_augmented": "ResNet-34 heatmap + geometry",
    "ebnet_full": "EB-Net (192 × 256)",
    "ebnet": "EB-Net (96 × 128)",
}
METRICS = {
    "abs_wl_err_mm": "MAE (mm)",
    "ape_pct": "MAPE (%)",
    "landmark_err_px": "Endpoint (px)",
}


def load_splits():
    parts = {
        s: AntLandmarkDataset(s, annotations_path=ANNOTATIONS)
        for s in ("train", "val", "test")
    }
    names = [r["image_name"] for ds in parts.values() for r in ds._index]
    assert len(names) == len(set(names)) == 804
    return parts


def annotations(dataset):
    return pd.DataFrame(dataset._index).set_index("image_name").sort_index()


def read_export(folder):
    path = DATA / "saved" / folder / "val/predictions.csv"
    if folder == "final804_heatmap_augmented" or folder.startswith("grid804_"):
        run = ROOT_PATH / "saved" / folder
        checkpoint = run / "model_best.pth"
        if (run / "VALIDATION_PENDING").exists() or (
            checkpoint.is_file()
            and checkpoint.stat().st_mtime_ns > path.stat().st_mtime_ns
        ):
            raise ValueError(
                f"Stale validation predictions for {folder}. Rerun inference."
            )
    # Several older exports contain physical estimates from a superseded calibration.
    columns = ["image", *XY, "pred_wl_mm", "true_wl_mm", "abs_err_mm"]
    return pd.read_csv(path, usecols=columns).set_index("image", verify_integrity=True)


def baseline(train, truth, exported):
    """Refit on training labels and check the saved validation predictions."""
    mean = fit_mean_landmarks(train)
    size = torch.tensor(truth[["width", "height"]].values, dtype=torch.float32)
    scale = torch.tensor(truth.px_per_mm.values, dtype=torch.float32)
    pred = mean.expand(len(truth), -1)
    points = landmarks_to_px(pred, size).numpy()
    length = predicted_wl_mm(pred, size, scale).numpy()
    np.testing.assert_allclose(
        length, exported.loc[truth.index, "pred_wl_mm"], rtol=2e-6
    )
    return mean.numpy(), points, (truth.wl_mm - length).abs()


def endpoint_errors(pred, truth):
    """Mean distance over both landmarks for each aligned image, in pixels."""
    assert pred.index.equals(truth.index)
    points = pred[XY].to_numpy().reshape(-1, 2, 2)
    manual = np.stack(truth.landmarks_px).reshape(-1, 2, 2)
    return np.linalg.norm(points - manual, axis=2).mean(axis=1)


def validation_scores(exports, truth):
    """Verify the pairing and manual calibration before scoring each photograph equally."""
    scores, residuals = {}, {}
    for key, frame in exports.items():
        pred = frame.sort_index()
        assert pred.index.is_unique and pred.index.equals(truth.index)
        np.testing.assert_allclose(pred.true_wl_mm, truth.wl_mm, rtol=2e-5)
        length = np.hypot(pred.pred_x2 - pred.pred_x1, pred.pred_y2 - pred.pred_y1)
        np.testing.assert_allclose(
            pred.pred_wl_mm, length / truth.px_per_mm, rtol=2e-5, atol=1e-5
        )
        error = pred.pred_wl_mm - truth.wl_mm
        residuals[key] = error
        pct = 100 * error.abs() / truth.wl_mm
        scores[key] = {
            "Model": MODELS[key],
            "MAE (mm)": error.abs().mean(),
            "Bias (mm)": error.mean(),
            "MAPE (%)": pct.mean(),
            "Median (%)": pct.median(),
            "P90 (%)": pct.quantile(0.9),
            "Within 5% (%)": 100 * pct.le(5).mean(),
            "Within 10% (%)": 100 * pct.le(10).mean(),
            "Endpoint (px)": endpoint_errors(pred, truth).mean(),
        }
    table = pd.DataFrame.from_dict(scores, orient="index")
    return table.sort_values("MAE (mm)"), pd.DataFrame(residuals)


def run_dir(key):
    return ROOT_PATH / "saved" / f"final804_{key}"


def read_history(folder):
    log = (folder / "info.log").read_text()
    pattern = (
        r" - INFO -\s+(epoch|loss|val_loss|WL_MAE_mm|val_WL_MAE_mm)\s*:\s*([-\d.eE+]+)$"
    )
    epochs = []
    for field, value in re.findall(pattern, log, re.MULTILINE):
        if field == "epoch":
            epochs.append({"epoch": int(value)})
        else:
            epochs[-1][field] = float(value)
    stamps = re.findall(r"^\d{4}-\d{2}-\d{2} [\d:,]{12}", log, re.MULTILINE)
    start, end = [pd.Timestamp(t.replace(",", ".")) for t in (stamps[0], stamps[-1])]
    return pd.DataFrame(epochs).set_index("epoch"), (end - start).total_seconds() / 60


def training_costs():
    cpu = pd.read_csv(DATA / "saved/final804_cpu_ms.csv")
    cpu["key"] = cpu.run.str.removeprefix("final804_")
    assert cpu.key.is_unique and set(cpu.key) == set(MODELS) - {"mean"}
    histories, costs = {}, {"mean": {"Parameters": 4}}
    for row in cpu.itertuples():
        folder = run_dir(row.key)
        history, minutes = read_history(folder)
        histories[row.key] = history
        net = instantiate(
            OmegaConf.load(folder / "config.yaml").model, pretrained=False
        )
        costs[row.key] = {
            "Parameters": sum(p.numel() for p in net.parameters() if p.requires_grad),
            "Epochs": len(history),
            "Best epoch": history.val_WL_MAE_mm.idxmin(),
            "Logged min": minutes,
            "CPU ms/image": row.cpu_ms_per_image,
        }
    return (
        histories,
        pd.DataFrame.from_dict(costs, orient="index"),
        cpu.machine.unique(),
    )


def historical_scores():
    folders = {
        "mean": "mean_landmarks",
        "linear": "comparison_baseline40",
        "wl005": "wl_weight_005",
        "augmented": "comparison_augmented",
        "efficientnet": "comparison_efficientnet",
        "efficientnet_augmented": "comparison_efficientnet_augmented",
        "heatmap": "comparison_heatmap",
        "heatmap_augmented": "comparison_heatmap_augmented",
        "early": "baseline_review",
    }
    errors = {}
    for key, folder in folders.items():
        frame = read_export(folder).sort_index()
        errors[MODELS.get(key, "ResNet-34 linear (earlier run)")] = (
            frame.pred_wl_mm - frame.true_wl_mm
        ).abs()
    table = pd.DataFrame(errors)
    assert len(table) == 75 and table.notna().all().all()
    return table.mean().sort_values().to_frame("Original validation MAE (mm), n=75")


def paired_intervals(differences):
    """Each vector contains within-image differences, with one row per specimen."""
    rows = {
        label: [delta.mean(), *bootstrap_ci(delta)]
        for label, delta in differences.items()
    }
    return pd.DataFrame.from_dict(
        rows, orient="index", columns=["Mean difference", "95% low", "95% high"]
    )


def ebnet_comparison(residuals, references):
    errors = residuals.abs()
    delta = errors[references].rsub(errors.ebnet_full, axis="index")
    table = paired_intervals(delta).rename(
        index=MODELS, columns={"Mean difference": "Δ MAE (mm)"}
    )
    table[f"EB-Net wins (of {len(errors)})"] = delta.lt(0).sum().rename(index=MODELS)
    return table.rename_axis("Reference")


def predict_photos(names, run):
    return qc.predict_images(
        [PHOTOS / n for n in names],
        [run],
        "cpu",
        batch_size=8,
        flip=qc.trained_with_flip([run]),
        log_every=0,
    )


def evaluate_test(dataset, winner):
    """Reproduce the original test comparison before the hyperparameter search."""
    assert winner == "heatmap_augmented"
    names = [r["image_name"] for r in dataset._index]
    pred = predict_photos(names, run_dir(winner))
    points = pred["points"][0] / np.tile(pred["sizes"], (1, 2))
    selected = error_table(dataset._index, points)
    linear = predict_test(run_dir("linear"), "cpu", batch_size=8)
    frames = {
        k: f.set_index("image").sort_index()
        for k, f in {"linear": linear, winner: selected}.items()
    }
    assert all(f.index.equals(pd.Index(sorted(names))) for f in frames.values())
    return frames


def test_differences(frames, winner, label, subset=None):
    delta = frames[winner][list(METRICS)] - frames["linear"][list(METRICS)]
    if subset is not None:
        delta = delta.loc[subset]
    return {
        f"{label} · augmented heatmap minus linear, {name}": delta[col]
        for col, name in METRICS.items()
    }


def cohort_scores(frames, original_names):
    names = frames["linear"].index
    cohort = pd.Series(
        np.where(names.isin(original_names), "Previously annotated", "Newly annotated"),
        index=names,
    )
    rows = {
        MODELS[k]: f.groupby(cohort).agg(
            Images=("ape_pct", "size"),
            MAE_mm=("abs_wl_err_mm", "mean"),
            MAPE_pct=("ape_pct", "mean"),
            Endpoint_px=("landmark_err_px", "mean"),
        )
        for k, f in frames.items()
    }
    return pd.concat(rows, names=["Model", "Test cohort"]), cohort.eq("Newly annotated")


def model_changes(residuals, scores, pairs):
    """Variant minus reference on the same validation specimens."""
    errors = residuals.abs()
    rows = []
    for reference, variant in pairs:
        delta = errors[variant] - errors[reference]
        low, high = bootstrap_ci(delta)
        rows.append(
            {
                "Reference": MODELS[reference],
                "Variant": MODELS[variant],
                "Improved": delta.lt(0).sum(),
                "Tied": delta.eq(0).sum(),
                "Δ MAE (mm)": delta.mean(),
                "95% low": low,
                "95% high": high,
                "Δ endpoint (px)": scores.at[variant, "Endpoint (px)"]
                - scores.at[reference, "Endpoint (px)"],
            }
        )
    return pd.DataFrame(rows).set_index(["Reference", "Variant"])


def size_errors(truth, residuals):
    """Compare relative errors in thirds defined solely by the manual length."""
    group = pd.qcut(truth.wl_mm, 3, labels=["Small", "Medium", "Large"])
    pct = 100 * residuals.abs().div(truth.wl_mm, axis="index")
    sizes = truth.wl_mm.groupby(group, observed=True).agg(["size", "min", "max"])
    means = pct.groupby(group, observed=True).mean().T
    means.columns = [
        f"{label} ({row['min']:.2f}–{row['max']:.2f} mm, n={int(row['size'])})"
        for label, row in sizes.iterrows()
    ]
    return means.rename(index=MODELS).rename_axis("Validation MAPE (%)")


def heatmap_loss_limits(truth, side=96, sigma=2):
    """Cross-entropy in nats for a uniform map and the exact Gaussian target."""
    points = np.stack(truth.landmarks_px).reshape(-1, 2, 2)
    centers = points / truth[["width", "height"]].to_numpy()[:, None, :] * (side - 1)
    # The Gaussian is separable. Add the x and y entropies for each endpoint.
    weights = np.exp(-0.5 * ((np.arange(side) - centers[..., None]) / sigma) ** 2)
    probabilities = weights / weights.sum(axis=-1, keepdims=True)
    entropy = -(probabilities * np.log(probabilities.clip(min=1e-300))).sum(
        axis=(-1, -2)
    )
    return np.log(side**2), entropy.mean()


def error_extremes(truth, residuals):
    pct = 100 * residuals.abs().div(truth.wl_mm, axis="index")
    return pd.DataFrame(
        {
            "Smallest error": pct.idxmin().str.removesuffix(".jpg"),
            "Min (%)": pct.min(),
            "Largest error": pct.idxmax().str.removesuffix(".jpg"),
            "Max (%)": pct.max(),
        }
    ).rename(index=MODELS)


def checkpoint_losses(histories):
    rows = {}
    for key, history in histories.items():
        best = history.val_WL_MAE_mm.idxmin()
        row = history.loc[best]
        objective = "Smooth L1"
        if key == "wl005":
            objective = "Smooth L1 + WL"
        elif key.startswith("heatmap"):
            objective = "Cross-entropy"
        elif key.startswith("ebnet"):
            objective = "MSE"
        rows[MODELS[key]] = [objective, best, row.loss, row.val_loss, row.val_WL_MAE_mm]
    return pd.DataFrame.from_dict(
        rows,
        orient="index",
        columns=[
            "Objective",
            "Epoch",
            "Training window",
            "Validation loss",
            "Batch MAE (mm)",
        ],
    )
