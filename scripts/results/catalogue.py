"""Catalogue agreement and QC for section 9 of notebook 10."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts import flag_new_images as qc
from scripts.results import analysis, review
from src.utils.io_utils import ROOT_PATH

FINAL = ROOT_PATH / "outputs/final"
OUT = FINAL / "catalogue"
DATA = analysis.DATA
PIXELS = [
    "width",
    "height",
    *analysis.XY,
    "pred_wl_px",
    "n_models",
    "confidence",
    "flip_px",
    "flip_rel",
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compatible_cache(stored, expected):
    """The E-to-C rename removed fold spread, preserving single-model pixels and masks."""
    if stored == expected:
        return True
    # Accept only the verified 1bcd253 → ed4d2d1 transition. All other inputs,
    # including the actual cache file's checksum, must still match.
    old = "a0f97b96ef0acb76146a8e01568962df21cabb576c4f29c9004f48b5cb4654a8"
    new = "c88eea01718cc7ea530d42e555d9a49660997ff37e3a65e7ff35f293c59fb568"
    if isinstance(stored, dict):
        inputs = stored["model"]
        key = str(Path(qc.__file__).relative_to(ROOT_PATH))
    else:
        inputs, key = stored[0], 0
    if inputs[key] == old:
        inputs[key] = new
    return stored == expected


def pixel_predictions(run, names, flagged):
    """Reuse section 7 outputs and cache the missing original/flip pairs for C."""
    OUT.mkdir(exist_ok=True, parents=True)
    paths = [analysis.PHOTOS / name for name in names]
    inputs = [
        run / "model_best.pth",
        run / "config.yaml",
        Path(qc.__file__),
        ROOT_PATH / "scripts/predict_oof.py",
        ROOT_PATH / "src/model/landmark_heatmap.py",
        ROOT_PATH / "src/datasets/ant_landmarks.py",
    ]
    signature = {
        "model": {str(p.relative_to(ROOT_PATH)): digest(p) for p in inputs},
        "torch": str(torch.__version__),
        "photos": [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in paths],
    }
    assert qc.trained_with_flip([run])
    cache, meta = OUT / "pixels.csv", OUT / "pixels.json"
    if (
        cache.exists()
        and meta.exists()
        and compatible_cache(
            json.loads(meta.read_text()), dict(signature, sha256=digest(cache))
        )
    ):
        pixels = pd.read_csv(cache, index_col="image")[PIXELS]
    else:
        seen = flagged[PIXELS]
        missing = [n for n in names if n not in seen.index]
        pred = qc.predict_images(
            [analysis.PHOTOS / n for n in missing],
            [run],
            "cpu",
            batch_size=8,
            flip=True,
            log_every=50,
        )
        fresh = qc.prediction_table(missing, pred).set_index("image")
        pixels = pd.concat([seen, fresh[PIXELS]]).loc[names]
        pixels.to_csv(cache)
        meta.write_text(json.dumps(dict(signature, sha256=digest(cache)), indent=2))
    assert pixels.index.is_unique and pixels.index.tolist() == list(names)
    np.testing.assert_allclose(
        pixels.loc[flagged.index, PIXELS], flagged[PIXELS], atol=2e-4
    )
    return pixels.reset_index()


def mask_measurements(names):
    """Refresh body measurements if the photos, masks or implementation change."""
    paths = [
        p
        for name in names
        for p in (
            analysis.PHOTOS / name,
            DATA / "images/mask" / Path(name).with_suffix(".png"),
        )
    ]
    key = [
        digest(Path(qc.__file__)),
        [
            [p.name, p.stat().st_size, p.stat().st_mtime_ns] if p.exists() else None
            for p in paths
        ],
    ]
    cache, meta = OUT / "masks.csv", OUT / "masks.json"
    if (
        cache.exists()
        and meta.exists()
        and compatible_cache(json.loads(meta.read_text()), [key, digest(cache)])
    ):
        return pd.read_csv(cache)
    body = review.masked_body(names)
    body.to_csv(cache, index=False)
    meta.write_text(json.dumps([key, digest(cache)]))
    return body


def measurements(parts):
    """Align R vectors by position, then join each profile by its full filename."""
    import rdata

    archive = rdata.read_rda(ROOT_PATH / "mor_dig.RData")
    frame = archive["mor_dig"].reset_index(drop=True)
    frame.insert(0, "species", archive["spe"])
    frame.insert(0, "image", pd.Series(archive["ant"]) + "_p_1")
    assert len(frame) == frame.image.nunique() == frame.species.nunique() == 3542
    pd.testing.assert_frame_equal(
        frame.sort_values("image").reset_index(drop=True),
        pd.read_csv(DATA / "mor_dig.csv").sort_values("image").reset_index(drop=True),
        check_dtype=False,
        check_exact=True,
    )
    frame["image"] += ".jpg"
    frame = frame.set_index("image")[["species", "WL"]].rename(
        columns={"WL": "catalogue_mm"}
    )
    manual = pd.concat(
        [analysis.annotations(ds).assign(split=split) for split, ds in parts.items()],
        verify_integrity=True,
    )
    assert len(manual) == 804 and manual.index.isin(frame.index).all()
    frame = frame.join(
        manual[["split", "wl_mm", "px_per_mm"]].rename(
            columns={"wl_mm": "manual_mm", "px_per_mm": "manual_px_per_mm"}
        )
    )
    frame["split"] = frame.split.fillna("unannotated")
    repeat = pd.read_csv(DATA / "WL_comparison_errors_150.csv").set_index("image")
    frame["repeat_mm"] = repeat.WL_real_stud
    frame["manual_diff_pct"] = 100 * (frame.manual_mm / frame.catalogue_mm - 1)
    return frame


def pass_without_a(scored):
    """Ablate both catalogue tests, retaining the validity and pixel requirements."""
    without = scored.assign(flag_A_wl_range=False, off_scale=False, z_wl=0.0)
    return ~qc.review_decisions(qc.combine_new(without)).needs_review


def screen_catalogue(frame, run, flagged, scales):
    """Apply section 7 references and rules anew. Only pixel inputs are cached."""
    from scripts.finalize_scale import verify_export

    selected = pd.read_csv(DATA / "heatmap_grid.csv", index_col="Run")[
        "MAE (mm)"
    ].idxmin()
    assert run.name == selected
    current = verify_export(
        pd.read_csv(DATA / "scale_auto.csv"),
        pd.read_csv(analysis.ANNOTATIONS),
        pd.read_csv(DATA / "mor_dig.csv"),
    )
    pd.testing.assert_frame_equal(scales, current)
    pixels = pixel_predictions(run, frame.index, flagged)
    body = mask_measurements(frame.index)
    refs = FINAL / "references.csv"
    model = FINAL / f"model_{run.name}.csv"
    species = frame.species.rename(index=qc.image_key)
    scored = review.screen(
        pixels,
        current,
        species=species,
        data_ref=pd.read_csv(refs),
        model_ref=pd.read_csv(model),
        body=body,
    )
    scored["pass_without_A"] = pass_without_a(scored)
    check = ["pred_wl_mm", "px_per_mm", "flag_level", "needs_review", "checks_fired"]
    pd.testing.assert_frame_equal(
        scored.loc[flagged.index, check], flagged[check], check_dtype=False
    )
    data = frame.join(scored, validate="one_to_one").join(
        current.set_index("image")[["source", "legend_raw", "len_px", "scale_mm"]]
    )
    data["model_manual_mm"] = data.pred_wl_px / data.manual_px_per_mm
    data["valid"] = np.isfinite(data.pred_wl_mm) & data.pred_wl_mm.gt(0)
    data["matched"] = (
        data.valid & data.catalogue_mm.gt(0) & np.isfinite(data.catalogue_mm)
    )
    data["diff_mm"] = data.pred_wl_mm - data.catalogue_mm
    data["diff_pct"] = 100 * data.diff_mm / data.catalogue_mm
    assert data.index.equals(scored.index) and data.needs_review.notna().all()
    assert (data.valid | data.needs_review).all()
    assert (data.pass_without_A | data.needs_review).all()
    data["run"] = run.name
    data["model_manual_diff_mm"] = data.model_manual_mm - data.catalogue_mm
    data["manual_diff_mm"] = data.manual_mm - data.catalogue_mm
    data.to_csv(OUT / "measurements.csv")
    sources = [
        run / "model_best.pth",
        run / "config.yaml",
        DATA / "scale_auto.csv",
        ROOT_PATH / "mor_dig.RData",
        analysis.ANNOTATIONS,
        DATA / "WL_comparison_errors_150.csv",
        refs,
        model,
        FINAL / f"model_{run.name}_images.csv",
        Path(qc.__file__),
        Path(review.__file__),
        Path(__file__),
        OUT / "pixels.csv",
        OUT / "masks.csv",
    ]
    pd.Series(
        {str(p.relative_to(ROOT_PATH)): digest(p) for p in sources}, name="sha256"
    ).to_csv(OUT / "inputs.csv", index_label="file")
    return data


def agreement(reference, estimate):
    """Agreement on aligned pairs. R² uses the identity line without fitting."""
    assert reference.index.equals(estimate.index)
    assert (
        np.isfinite(reference).all()
        and reference.gt(0).all()
        and np.isfinite(estimate).all()
    )
    delta = estimate - reference
    pct = 100 * delta.abs() / reference
    return {
        "n": len(delta),
        "MAE (mm)": delta.abs().mean(),
        "Median |Δ| (mm)": delta.abs().median(),
        "MAPE (%)": pct.mean(),
        "Bias (mm)": delta.mean(),
        "RMSE (mm)": np.sqrt((delta**2).mean()),
        "r": reference.corr(estimate),
        "R²": 1 - (delta**2).sum() / ((reference - reference.mean()) ** 2).sum(),
        **{f"<{t}%": 100 * pct.lt(t).mean() for t in (5, 10, 20)},
    }


def pairwise(data):
    """Use identical photographs for every contrast within each cohort."""
    rows, intervals = {}, {}
    common = data.loc[data.matched & data.manual_mm.notna()]
    for name, part in [
        ("Annotated", common),
        ("Test", common[common.split.eq("test")]),
    ]:
        c, m, h, a = (
            part.catalogue_mm,
            part.manual_mm,
            part.model_manual_mm,
            part.pred_wl_mm,
        )
        for label, x, y in [
            ("Catalogue → manual", c, m),
            ("Catalogue → model (M)", c, h),
            ("Catalogue → model (A)", c, a),
            ("Manual → model (M)", m, h),
            ("Manual → model (A)", m, a),
            ("Model (M) → model (A)", h, a),
        ]:
            rows[name, label] = agreement(x, y)
        for scale, pred in [("Manual", h), ("Automatic", a)]:
            d = (pred - c).abs() - (m - c).abs()
            low, high = review.bootstrap_ci(d)
            intervals[name, scale] = {
                "n": len(d),
                "Δ MAE (mm)": d.mean(),
                "95% low": low,
                "95% high": high,
            }
    return (
        pd.DataFrame.from_dict(rows, orient="index").rename_axis(
            ["Sample", "Reference → estimate"]
        ),
        pd.DataFrame.from_dict(intervals, orient="index").rename_axis(
            ["Sample", "Model scale"]
        ),
    )


def all_manual_scales(data):
    """Keep the seven uncalibrated images for the manual-scale comparison."""
    rows = {}
    annotated = data.loc[data.manual_mm.notna()]
    for name, part in [
        ("Annotated", annotated),
        ("Test", annotated[annotated.split.eq("test")]),
    ]:
        for method, values in [
            ("Manual", part.manual_mm),
            ("Model (M)", part.model_manual_mm),
        ]:
            rows[name, method] = agreement(part.catalogue_mm, values)
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis(
        ["Sample", "Method"]
    )


def coverage(data):
    ref = data.catalogue_mm.gt(0) & np.isfinite(data.catalogue_mm)
    return pd.Series(
        {
            "Photographs": len(data),
            "Catalogue WL": ref.sum(),
            "Accepted scale": (~data.missing_scale).sum(),
            "Valid WL": data.valid.sum(),
            "Invalid after calibration": (~data.missing_scale & ~data.valid).sum(),
            "Zero WL": data.pred_wl_mm.eq(0).sum(),
            "Matched valid WL": data.matched.sum(),
            "QC alarms": data.flag_any.sum(),
            "No scale": data.missing_scale.sum(),
            "No scale and alarm": (data.missing_scale & data.flag_any).sum(),
            "Other incomplete only": (
                data.qc_unavailable & ~data.flag_any & ~data.missing_scale
            ).sum(),
            "Review": data.needs_review.sum(),
            "Pass": (~data.needs_review).sum(),
        },
        name="Photos",
    )


def catalogue_scores(data):
    calibrated = data.loc[~data.missing_scale & data.catalogue_mm.gt(0)]
    matched = data.loc[data.matched]
    groups = {
        "Calibrated incl. zeros": calibrated,
        "Valid before QC": matched,
        "Pass without A": matched[matched.pass_without_A],
        "Pass all checks": matched[~matched.needs_review],
        "Valid sent to review": matched[matched.needs_review],
    }
    return pd.DataFrame.from_dict(
        {name: agreement(g.catalogue_mm, g.pred_wl_mm) for name, g in groups.items()},
        orient="index",
    )


def stratify(data):
    """Fix the groups before filtering, and retain coverage within each."""
    matched = data.loc[data.matched]
    size = pd.qcut(matched.catalogue_mm, 4, precision=2)
    sources = matched.source.value_counts()
    rows = {}
    for label, groups in [
        ("WL (mm)", size),
        (
            "Source",
            matched.source.where(
                matched.source.isin(sources[sources >= 50].index), "Other"
            ),
        ),
    ]:
        for key, part in matched.groupby(groups, observed=True):
            passed = part.loc[~part.needs_review]
            before, after = [
                agreement(g.catalogue_mm, g.pred_wl_mm) for g in (part, passed)
            ]
            rows[label, str(key)] = {
                "Valid": len(part),
                "Pass": len(passed),
                "Bias (mm)": before["Bias (mm)"],
                "MAE (mm)": before["MAE (mm)"],
                "MAPE (%)": before["MAPE (%)"],
                "Pass MAPE (%)": after["MAPE (%)"],
            }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis(
        ["Group", "Stratum"]
    )


def manual_outliers(frame, scales):
    """Inspect extremes in either mm or percent alongside automatic bar estimates."""
    manual = frame.dropna(subset=["manual_mm"]).copy()
    top = (
        manual.manual_diff_pct.abs()
        .nlargest(5)
        .index.union(
            (manual.manual_mm - manual.catalogue_mm).abs().nlargest(5).index, sort=False
        )
    )
    rows = manual.loc[top].join(scales.set_index("image")[["px_per_mm"]])
    rows["bar_diff_pct"] = 100 * (rows.px_per_mm / rows.manual_px_per_mm - 1)
    return rows[
        ["catalogue_mm", "manual_mm", "repeat_mm", "manual_diff_pct", "bar_diff_pct"]
    ]


def save_table(table, name, decimals=4):
    """Preserve full precision in the report files."""
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / f"{name}.csv")
    return table.round(decimals)


def example_rows(data):
    """Largest relative discrepancies for the two review decisions, plus a collapse."""
    valid = data.loc[data.matched]
    names = [
        group.diff_pct.abs().idxmax()
        for group in (valid[valid.needs_review], valid[~valid.needs_review])
    ]
    names.append(data.loc[data.pred_wl_mm.eq(0)].index[0])
    return data.loc[names]


def matched_summary(pairs):
    """Select only contrasts with catalogue WL as denominator."""
    methods = {
        "Catalogue → manual": "Manual digitisation",
        "Catalogue → model (M)": "Model, manual scale",
        "Catalogue → model (A)": "Model, automatic scale",
    }
    table = pairs.loc[pairs.index.get_level_values(1).isin(methods)]
    return (
        table[["n", "MAE (mm)", "MAPE (%)"]]
        .rename(index=methods, level=1)
        .rename(columns={"n": "N"})
        .rename_axis(["Population", "Measurement method"])
    )


def compact_agreement(scores):
    labels = {
        "Valid before QC": "Before QC",
        "Pass without A": "After QC without A",
        "Pass all checks": "After all checks",
        "Valid sent to review": "Valid lengths requiring review",
    }
    return (
        scores.loc[list(labels), ["n", "MAE (mm)", "MAPE (%)"]]
        .rename(index=labels, columns={"n": "N"})
        .rename_axis("Valid measurements")
    )


def report_table(table, name):
    """Export at full precision, then format counts, lengths and percentages."""
    table.to_csv(OUT / f"{name}.csv")
    formats = {}
    for col in table.columns:
        if pd.api.types.is_integer_dtype(table[col]):
            formats[col] = "{:,}"
        else:
            formats[col] = "{:.2f}" if col.endswith("(%)") else "{:.4f}"
    return table.style.format(formats, na_rep="—")
