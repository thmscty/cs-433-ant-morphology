"""Scale reading and review decisions for the selected heatmap in notebook 10."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from scripts import flag_new_images as qc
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
from src.utils.scale_detection import detect_bar, legend_text, parse_mm, source_of

LEVELS = ["ok", "review", "high", "scale_error"]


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


def screen(predictions, scales, *, species, data_ref, model_ref):
    meta = add_auto_scale(predictions.assign(true_wl_mm=np.nan), scales)
    meta = meta[["image", "auto_px_per_mm"]].rename(
        columns={"auto_px_per_mm": "px_per_mm"}
    )
    meta["genus"] = meta.image.map(qc.image_key).map(species).map(qc.genus_of)
    settings = qc.parse_args(["flag", "--images-dir", str(PHOTOS)])
    body = masked_body(predictions.image)
    return qc.flag_table(
        predictions, meta, body, data_ref, model_ref, settings
    ).set_index("image")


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
    return (
        partial(screen, species=morph.species, data_ref=refs, model_ref=model_ref),
        extra,
    )


def screen_cohorts(screen_images, run, scales, val_names, test_names, extra):
    """Use one checkpoint for all screened photos, including the test split."""
    names = list(val_names) + list(test_names) + list(extra)
    assert len(names) == len(set(names))
    predictions = qc.prediction_table(names, predict_photos(names, run))
    flagged = screen_images(predictions, scales)
    flagged["cohort"] = np.select(
        [flagged.index.isin(val_names), flagged.index.isin(test_names)],
        ["Validation", "Test"],
        default="Unannotated demo",
    )
    return flagged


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
    rows = {}
    for label, pred in estimates.items():
        target = truth.wl_mm.loc[pred.index]
        error = (pred - target).abs()
        rows[label] = {
            "Images": len(pred),
            "MAE (mm)": error.mean(),
            "MAPE (%)": (100 * error / target).mean(),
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
            "Reviewed below threshold": (review & usable & ~large).sum(),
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


def read_legends(photos, scales, originals):
    """Use the local OCR engine when installed, otherwise parse the archived readings."""
    try:
        import easyocr

        reader = easyocr.Reader(
            ["en"], gpu=False, download_enabled=False, verbose=False
        )
    except (ImportError, FileNotFoundError):
        reader = None
    print("Legend source:", "live EasyOCR" if reader else "archived EasyOCR text")
    allowed = originals.groupby(originals.image.map(source_of)).scale.apply(set)
    cached = scales.set_index("image").legend_raw
    rows = []
    for name, image in photos.items():
        source = source_of(name)
        bar = detect_bar(image, source)
        text = ""
        if bar:
            text = legend_text(image, bar, reader) if reader else cached.at[name]
        mm = parse_mm(text)
        accepted = bar is not None and mm in allowed.get(source, set(originals.scale))
        rows.append(
            dict(
                image=name,
                len_px=bar["len_px"] if bar else np.nan,
                scale_mm=mm,
                legend_raw=text,
                check=not accepted,
                px_per_mm=bar["len_px"] / mm if accepted else np.nan,
            )
        )
    return pd.DataFrame(rows).set_index("image")


def scale_coverage(scales):
    """Count all catalogue images, including missed bars and rejected OCR values."""
    group = scales.source.where(
        scales.source.isin(["casent", "antweb", "anic"]), "Other"
    )
    table = scales.groupby(group).check.agg(Images="size", Rejected="sum")
    table["Accepted"] = table.Images - table.Rejected
    table["Coverage (%)"] = 100 * table.Accepted / table.Images
    return table.sort_values("Images", ascending=False)


def scale_audit(labels, scales):
    """Check bar localization and legend recognition separately on digitized images."""
    data = labels.merge(scales, on="image", how="left", validate="one_to_one")
    assert data.check.notna().all()
    data["cohort"] = np.where(data.original_500, "Original 500", "Added 304")
    manual_px = np.hypot(data.X2_scale - data.X1_scale, data.Y2_scale - data.Y1_scale)
    data["bias_px"] = data.len_px - manual_px
    data["error_pct"] = 100 * (data.px_per_mm / (manual_px / data.scale) - 1).abs()
    data["wrong_legend"] = ~np.isclose(data.scale_mm, data.scale)
    return (
        data.loc[~data.check]
        .groupby("cohort")
        .agg(
            Accepted=("image", "size"),
            **{
                "Wrong legend": ("wrong_legend", "sum"),
                "Median bar bias (px)": ("bias_px", "median"),
                "Median calibration error (%)": ("error_pct", "median"),
                "Above 5%": ("error_pct", lambda values: values.gt(5).sum()),
                "Above 10%": ("error_pct", lambda values: values.gt(10).sum()),
            }
        )
    )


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
