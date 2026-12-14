"""Apply the scale-extraction notebook's export without changing ground truth."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd


def load_scale_table(path):
    """Read a finalized export, allowing an absent or unfinished OCR cache."""
    path = Path(path)
    if not path.exists():
        warnings.warn(
            f"Automatic scale export missing: {path}. Run notebooks/"
            "02_extract_scale_yolo.ipynb. automatic mm results are unavailable."
        )
        return None
    table = pd.read_csv(path)
    required = {"image", "px_per_mm", "check"}
    if not required.issubset(table.columns):
        if {"image", "len_px", "legend_raw"}.issubset(table.columns):
            warnings.warn(
                f"Automatic scale cache is unfinished: {path}. "
                "Finish the extraction notebook's export section; "
                "automatic mm results are unavailable."
            )
            return None
        raise ValueError(f"Scale export requires columns {sorted(required)}")
    if table.image.isna().any() or table.image.duplicated().any():
        raise ValueError("Scale export must have unique, non-null image names")
    return table


def add_auto_scale(predictions, scales):
    """Join by filename. Missing, flagged or invalid scales produce no mm result.

    `check=False` means accepted by the extractor, not independently verified.
    The caller supplies scales=None when the optional export is unavailable.
    """
    result = predictions.copy()
    if result.image.duplicated().any():
        raise ValueError("Duplicate image names in predictions")
    if scales is None:
        result["auto_px_per_mm"] = np.nan
        result["auto_scale_status"] = "unavailable"
    else:
        required = {"image", "px_per_mm", "check"}
        if not required.issubset(scales.columns):
            raise ValueError(f"Scale export requires columns {sorted(required)}")
        if scales.image.isna().any() or scales.image.duplicated().any():
            raise ValueError("Scale export must have unique, non-null image names")
        table = scales.set_index("image")
        values = pd.to_numeric(result.image.map(table.px_per_mm), errors="coerce")
        flags = (
            result.image.map(table["check"]).astype("string").str.strip().str.lower()
        )
        present = result.image.isin(table.index)
        accepted = flags.eq("false").fillna(False)
        valid = np.isfinite(values) & (values > 0)
        result["auto_scale_status"] = np.select(
            [~present, ~accepted, ~valid],
            ["missing", "flagged", "invalid"],
            default="accepted",
        )
        result["auto_px_per_mm"] = values.where(present & accepted & valid)
    length_px = np.hypot(
        result.pred_x2 - result.pred_x1, result.pred_y2 - result.pred_y1
    )
    result["pred_wl_mm_auto"] = length_px / result.auto_px_per_mm
    result["abs_err_mm_auto"] = (result.pred_wl_mm_auto - result.true_wl_mm).abs()
    return result


def auto_scale_metrics(predictions):
    """Report coverage and paired errors; never disguise missing scales as successes."""
    accepted = predictions.auto_scale_status.eq("accepted")
    usable = (
        accepted
        & np.isfinite(predictions.pred_wl_mm_auto)
        & np.isfinite(predictions.true_wl_mm)
        & (predictions.true_wl_mm > 0)
        & np.isfinite(predictions.pred_wl_mm)
    )
    paired = predictions.loc[usable]
    auto_error = (paired.pred_wl_mm_auto - paired.true_wl_mm).abs()
    manual_error = (paired.pred_wl_mm - paired.true_wl_mm).abs()
    return {
        "auto_scale_coverage": float(accepted.mean()) if len(predictions) else 0.0,
        "auto_scale_accepted": int(accepted.sum()),
        "auto_scale_evaluated": int(usable.sum()),
        "auto_WL_MAE_mm": float(auto_error.mean()),
        "auto_WL_MAPE": float((100 * auto_error / paired.true_wl_mm).mean()),
        "manual_scale_WL_MAE_mm_paired": float(manual_error.mean()),
        "manual_scale_WL_MAPE_paired": float(
            (100 * manual_error / paired.true_wl_mm).mean()
        ),
    }
