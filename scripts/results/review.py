"""Scale reading and review decisions for the selected heatmap in notebook 06."""

import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from scripts import flag_new_images as qc
from scripts.evaluate_test import bootstrap_ci
from scripts.predict_oof import load_fold_model
from scripts.results.analysis import (
    ANNOTATIONS,
    DATA,
    PHOTOS,
    endpoint_errors,
    predict_photos,
)
from src.datasets.ant_landmarks import load_image
from src.utils.auto_scale import add_auto_scale, auto_scale_metrics
from src.utils.io_utils import ROOT_PATH

LEVELS = ["ok", "review", "high", "scale_error"]


def export_validation(predictions, scales):
    """Rebuild physical measurements separately from the original validation files."""
    folder = ROOT_PATH / "outputs/final/validation"
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in predictions.items():
        paired = add_auto_scale(frame.reset_index(), scales)
        paired.to_csv(folder / f"{name}.csv", index=False)


def compare_scales(predictions, scales):
    """Hold endpoints fixed and compare calibrations on accepted images only."""
    paired = add_auto_scale(predictions.reset_index(), scales)
    metrics = auto_scale_metrics(paired)
    accepted = paired.query("auto_scale_status == 'accepted'").set_index("image")
    summary = pd.DataFrame(
        {
            "Scale for the same predicted endpoints": ["Manual", "Automatic"],
            "Paired images": metrics["auto_scale_evaluated"],
            "WL MAE (mm)": [
                metrics["manual_scale_WL_MAE_mm_paired"],
                metrics["auto_WL_MAE_mm"],
            ],
            "WL MAPE (%)": [
                metrics["manual_scale_WL_MAPE_paired"],
                metrics["auto_WL_MAPE"],
            ],
        }
    ).set_index("Scale for the same predicted endpoints")
    return summary, accepted


def masked_body(names):
    return qc.body_lengths(names, PHOTOS, DATA / "images/mask", mask_only=True)


def screen(predictions, scales, *, species, data_ref, model_ref, body=None):
    meta = add_auto_scale(predictions.assign(true_wl_mm=np.nan), scales)
    meta = meta[["image", "auto_px_per_mm"]].rename(
        columns={"auto_px_per_mm": "px_per_mm"}
    )
    meta["genus"] = (
        meta.image.map(qc.image_key).map(species).map(qc.genus_of)
        if species is not None
        else None
    )
    settings = qc.parse_args(["flag", "--images-dir", str(PHOTOS)])
    if body is None:
        body = masked_body(predictions.image)
    scored = qc.flag_table(
        predictions, meta, body, data_ref, model_ref, settings
    ).set_index("image")
    return qc.review_decisions(scored)


def prepare_review(run, morph, train_names, annotated):
    """Freeze references before screening validation, test or demo images."""
    assert qc.trained_with_flip([run])
    demo = pd.read_csv(ROOT_PATH / "scripts/demo_images.txt")
    extra = sorted(set(demo.image) - set(annotated.image))
    catalogue = morph.reset_index()
    pool = qc.model_pool(catalogue, annotated, PHOTOS, extra)
    calibration = (
        np.random.default_rng(42).choice(sorted(pool), 64, replace=False).tolist()
    )
    excluded = (set(annotated.image) - set(train_names)) | set(extra) | set(calibration)
    assert set(calibration).isdisjoint(set(annotated.image) | set(extra))
    assert set(train_names).isdisjoint(excluded)

    labels = qc.annotated_table(ANNOTATIONS, PHOTOS, catalogue)
    body = masked_body(sorted(train_names)).rename(columns={"body_px": "body_mask_px"})
    refs = qc.build_data_references(
        catalogue,
        labels[labels.image.isin(train_names)],
        body.assign(body_bbox_px=np.nan),
        excluded,
    )
    predictions = predict_photos(calibration, run)
    model_ref = qc.build_model_references(predictions, predictions["sizes"])
    return refs, model_ref, extra, calibration


def screen_cohorts(run, morph, parts, labels, scales, previous):
    """Change only the scale export between the two passes through the current rules."""
    train, val, test = (
        [r["image_name"] for r in parts[k]._index] for k in ("train", "val", "test")
    )
    refs, model_ref, extra, calibration = prepare_review(run, morph, train, labels)
    names = sorted(val) + sorted(test) + extra
    assert len(names) == len(set(names))
    predictions = qc.prediction_table(names, predict_photos(names, run))
    body = masked_body(names)
    outputs = []
    for table in [scales, previous]:
        flagged = screen(
            predictions,
            table,
            species=morph.species,
            data_ref=refs,
            model_ref=model_ref,
            body=body,
        )
        flagged["cohort"] = np.select(
            [flagged.index.isin(val), flagged.index.isin(test)],
            ["Validation", "Test"],
            default="Unannotated demo",
        )
        outputs.append(flagged)
    # These exports are rebuilt each time. They are never inputs to the evaluation.
    folder = ROOT_PATH / "outputs" / "final"
    folder.mkdir(parents=True, exist_ok=True)
    refs.to_csv(folder / qc.DATA_REF_FILE, index=False)
    model_ref.to_csv(folder / f"model_{run.name}.csv", index=False)
    pd.Series(calibration, name="image").to_csv(
        folder / f"model_{run.name}_images.csv", index=False
    )
    for data, filename in zip(outputs, ["flags.csv", "previous_scale_flags.csv"]):
        data.to_csv(folder / filename)
    return outputs


def workload(flagged):
    """Union of missing calibration, an alarm and unavailable checks, by cohort."""
    rows = {}
    for name, group in flagged.groupby("cohort", sort=False):
        missing = group.missing_scale
        alarm = group.flag_level.isin(["review", "high", "scale_error"])
        manual = missing | alarm | group.qc_unavailable
        assert manual.equals(group.needs_review)
        rows[name] = {
            "Total": len(group),
            "No scale": missing.sum(),
            "QC flags": alarm.sum(),
            "Both": (missing & alarm).sum(),
            "QC incomplete only": (group.qc_unavailable & ~missing & ~alarm).sum(),
            "Review": manual.sum(),
            "Pass": (~manual).sum(),
            "Pass (%)": 100 * (~manual).mean(),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def pipeline_scores(flagged, truth):
    """Separate endpoint accuracy from automatic calibration and scale coverage."""
    data = flagged.loc[truth.index]
    manual = data.pred_wl_px / truth.px_per_mm
    accepted = data.pred_wl_mm.notna()
    estimates = {
        "Manual scale · all": manual,
        "Manual scale · paired": manual[accepted],
        "Automatic scale · paired": data.pred_wl_mm[accepted],
    }
    if "needs_review" in data:
        estimates["Automatic · flagged"] = data.pred_wl_mm[
            accepted & data.flag_level.ne("ok")
        ]
        estimates["Automatic · passed"] = data.pred_wl_mm[accepted & ~data.needs_review]
    rows = {}
    for label, pred in estimates.items():
        target = truth.wl_mm.loc[pred.index]
        error = (pred - target).abs()
        low, high = bootstrap_ci(error) if len(error) else (np.nan, np.nan)
        rows[label] = {
            "Images": len(pred),
            "95% low (mm)": low,
            "95% high (mm)": high,
            "MAE (mm)": error.mean(),
            "MAPE (%)": (100 * error / target).mean(),
            "P90 (%)": (100 * error / target).quantile(0.90),
            "Errors >10%": error.gt(0.1 * target).sum(),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def audit_flags(flagged, truth):
    audit = flagged.loc[truth.index]
    errors = {
        "Manual-scale WL error >10%": (
            (audit.pred_wl_px / truth.px_per_mm / truth.wl_mm - 1).abs(),
            0.10,
        ),
        "Automatic-scale WL error >10%": (
            (audit.pred_wl_mm / truth.wl_mm - 1).abs(),
            0.10,
        ),
        "Endpoint distance >2% diagonal": (
            endpoint_errors(audit, truth) / np.hypot(audit.width, audit.height),
            0.02,
        ),
    }
    review = audit.flag_level.ne("ok")
    rows = {}
    for label, (error, limit) in errors.items():
        usable, large = error.notna(), error.gt(limit)
        rows[label] = {
            "Evaluable": usable.sum(),
            "Large errors": large.sum(),
            "Caught": (review & large).sum(),
            "Missed": (~review & large).sum(),
            "QC alarms below threshold": (review & usable & ~large).sum(),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


@torch.inference_mode()
def demo_predictions(run, photos):
    """Expose the input channel and probability maps alongside the review signals."""
    net = load_fold_model(run, "cpu")[0]
    cfg = OmegaConf.load(run / "config.yaml")
    normalize = instantiate(cfg.transforms.instance_transforms.inference)["image"]
    inputs = torch.stack(
        [normalize(load_image(PHOTOS / name, int(cfg.img_size))) for name in photos]
    )
    output = net(image=inputs)
    logits = output["heatmap_logits"]
    maps = logits.flatten(2).softmax(-1).reshape_as(logits)
    flipped = qc.unflip(net(image=inputs.flip(-1))["pred_landmarks"].numpy())
    sizes = np.array([im.size for im in photos.values()])
    scale = np.tile(sizes, (1, 2))
    pred = {
        "sizes": sizes,
        "points": (output["pred_landmarks"].numpy() * scale)[None],
        "confidence": qc.heatmap_confidence(logits).numpy()[None],
        "flip_points": (flipped * scale)[None],
    }
    return qc.prediction_table(list(photos), pred), inputs[:, 0], maps.amax(1)


def scale_coverage(scales):
    """Count all catalogue images, including missed bars and rejected OCR values."""
    group = scales.source.where(
        scales.source.isin(["casent", "antweb", "anic"]), "Other"
    )
    table = scales.groupby(group).check.agg(Images="size", Rejected="sum")
    table["Accepted"] = table.Images - table.Rejected
    table["Coverage (%)"] = 100 * table.Accepted / table.Images
    return table.sort_values("Images", ascending=False)


def scale_audit(labels, scales, groups=None):
    """Check bar localization and legend recognition separately on digitized images."""
    data = labels.merge(scales, on="image", how="left", validate="one_to_one")
    assert data.check.notna().all()
    if groups is None:
        data["cohort"] = np.where(data.original_500, "Original 500", "Added 304")
    else:
        data["cohort"] = data.image.map(groups)
        if data.cohort.isna().any():
            raise ValueError("Incomplete split membership")
    manual_px = np.hypot(data.X2_scale - data.X1_scale, data.Y2_scale - data.Y1_scale)
    data["bias_px"] = data.len_px - manual_px
    data["error_pct"] = 100 * (data.px_per_mm / (manual_px / data.scale) - 1).abs()
    data["wrong_legend"] = ~np.isclose(data.scale_mm, data.scale)
    metrics = (
        data.loc[~data.check]
        .groupby("cohort")
        .agg(
            Accepted=("image", "size"),
            **{
                "Wrong legend": ("wrong_legend", "sum"),
                "Median bar bias (px)": ("bias_px", "median"),
                "Mean error (%)": ("error_pct", "mean"),
                "Median calibration error (%)": ("error_pct", "median"),
                "Above 5%": ("error_pct", lambda values: values.gt(5).sum()),
                "Above 10%": ("error_pct", lambda values: values.gt(10).sum()),
            },
        )
    )

    counts = data.groupby("cohort").size().rename("Total")
    result = counts.to_frame().join(metrics)
    for col in ["Accepted", "Wrong legend", "Above 5%", "Above 10%"]:
        result[col] = result[col].fillna(0).astype(int)
    result["Coverage (%)"] = 100 * result.Accepted / result.Total
    return result


def calibration_comparison(labels, parts, previous, current):
    """Report coverage and disagreement on each method's own and shared samples."""
    groups = {r["image_name"]: split for split, ds in parts.items() for r in ds._index}
    paired = set(previous.loc[~previous.check, "image"]) & set(
        current.loc[~current.check, "image"]
    )
    both = labels[labels.image.isin(paired)]
    rows = {}
    for name, table in [("Previous", previous), ("YOLO", current)]:
        rows[name] = scale_audit(labels, table, groups)
        rows[name + " · common"] = scale_audit(both, table, groups)
    return pd.concat(rows, names=["Extractor", "Split"])


def signal_audit(flagged, truth):
    """Individual checks can overlap. Restrict WL errors to calibrated photographs."""
    data = flagged.loc[truth.index]
    pct = 100 * (data.pred_wl_mm / truth.wl_mm - 1).abs()
    rows = {}
    for name, column in [
        ("A · length", "flag_A_wl_range"),
        ("B · proportion", "flag_B_wl_body"),
        ("C · peak", "flag_C_confidence"),
        ("C · flip", "flag_C_flip"),
    ]:
        subset = pct[data[column]].dropna()
        rows[name] = {
            "Flags": data[column].sum(),
            "Calibrated": len(subset),
            "MAPE (%)": subset.mean(),
            "Errors >10%": subset.gt(10).sum(),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def review_counts(flagged):
    """Count each screened photo once, including those with a missing scale."""
    counts = pd.crosstab(flagged.cohort, flagged.flag_level)
    counts = counts.reindex(index=flagged.cohort.unique(), columns=LEVELS, fill_value=0)
    counts.columns = ["No flag", "Review", "High priority", "Scale error"]
    counts.loc["All photos"] = counts.sum()
    counts.insert(0, "Photos", counts.sum(axis=1))
    counts["Flagged"] = counts.Photos - counts["No flag"]
    counts["Rate"] = counts.Flagged / counts.Photos
    return counts.rename_axis("Group")
