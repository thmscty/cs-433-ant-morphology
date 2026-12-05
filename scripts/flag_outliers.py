"""
Flag landmark predictions whose error looks too large (teacher feedback:
"if a species is an outlier compared to the others, we could remove it").

Independent checks on outputs/analysis/<model>/val_errors.csv:

A. Reference error: |pred WL - mor_dig WL| / mor_dig WL above a threshold.
   On annotated images it is skipped ("reference_disagreement") when mor_dig
   WL itself differs from the annotated WL by more than --ref-disagreement.
   Images without ground truth have no such guard.
B. Length vs genus: predicted WL/TL is a robust outlier within its genus
   while the mor_dig WL/TL is not (a genuinely odd ant is not blamed on the
   model). Reference: all mor_dig rows of the genus.
C. Position vs genus: angle or midpoint of the predicted WL segment is a
   robust outlier compared with ground-truth landmarks of the genus
   (data/WL_digitalized.csv), or of all images if too few genera qualify.
   On annotated images the true segment must not be an outlier itself
   (unusual framing is not blamed on the model); without ground truth this
   rule is skipped.
D. Model disagreement (only if val_errors.csv has `fold_spread_px`, e.g. from
   scripts/predict_unlabeled.py): robust z of the fold spread across all
   images above the threshold.

flag_level summarizes the checks: "scale_error" (pred / mor_dig WL ratio
beyond --scale-ratio-high / --scale-ratio-low while C and D, the pixel-space
checks, did not fire: the landmarks look fine, the mm conversion does not),
then "high" (>= 2 checks), "review" (1 check) and "ok". scale_error images
are also written to scale_errors.csv for the scale-extraction step.

Rows without ground truth (empty true_*) are supported. Rows without a mm
prediction (scale_status "no_scale", empty pred_wl_mm) skip A and B; C and D
work in pixels.

Nothing is deleted: the script writes outliers.csv and outliers_examples.png
next to val_errors.csv.

    python scripts/flag_outliers.py --model landmarks_resnet34_geomaug_s1
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.datasets.ant_landmarks import load_annotations  # noqa: E402

MAD_TO_SIGMA = 0.6745  # robust z = 0.6745 * (x - median) / MAD
EXT_RE = re.compile(r"\.jpe?g$", flags=re.IGNORECASE)
POSITION_FEATURES = ("angle_deg", "mid_x_rel", "mid_y_rel")
FLAGS = {
    "A": "flag_A_ref_error",
    "B": "flag_B_length_genus",
    "C": "flag_C_position",
    "D": "flag_D_fold_spread",
}


# ---------------------------------------------------------------- helpers


def strip_ext(name):
    """`casent0001_p_1.jpg` -> `casent0001_p_1` (mor_dig has no extension)."""
    return EXT_RE.sub("", str(name))


def genus_of(species):
    """Genus = first word of the species name."""
    return str(species).split()[0]


def merge_with_mor_dig(errors, mor_dig):
    """
    Attach species, genus, TL and WL from mor_dig to every prediction row.

    Image names are matched after stripping .jpg/.jpeg. Each image must match
    at most one mor_dig row; unmatched predictions keep NaN and are reported.
    """
    ref = mor_dig[["image", "species", "TL", "WL"]].copy()
    ref["key"] = ref["image"].map(strip_ext)
    ref = ref.drop(columns="image").rename(
        columns={"TL": "ref_tl_mm", "WL": "ref_wl_mm"}
    )
    ref["genus"] = ref["species"].map(genus_of)
    if ref["key"].duplicated().any():
        raise ValueError("mor_dig contains duplicated image names")

    out = errors.copy()
    out["key"] = out["image"].map(strip_ext)
    merged = out.merge(ref, on="key", how="left", validate="many_to_one")
    return merged.drop(columns="key")


def robust_z(values, reference, min_count=5, mad_floor=0.02):
    """
    Robust z-score of `values` against `reference`:
    0.6745 * (x - median(ref)) / MAD(ref), with
    MAD = max(MAD, mad_floor * |median|) so a genus whose reference values
    are (nearly) identical does not produce huge z-scores.

    Returns all-NaN when the reference has fewer than `min_count` finite
    values or the (floored) MAD is still zero (the z-score is then undefined).
    """
    values = np.asarray(values, dtype=float)
    reference = np.asarray(reference, dtype=float)
    reference = reference[np.isfinite(reference)]
    if len(reference) < min_count:
        return np.full(values.shape, np.nan)
    median = np.median(reference)
    mad = max(np.median(np.abs(reference - median)), mad_floor * abs(median))
    if mad == 0:
        return np.full(values.shape, np.nan)
    return MAD_TO_SIGMA * (values - median) / mad


def grouped_robust_z(
    values, groups, ref_values, ref_groups, min_count=5, mad_floor=0.02
):
    """robust_z computed separately within each group (genus)."""
    values = pd.Series(np.asarray(values, dtype=float))
    groups = pd.Series(np.asarray(groups, dtype=object))
    ref = pd.Series(np.asarray(ref_values, dtype=float))
    ref_groups = np.asarray(ref_groups, dtype=object)

    z = pd.Series(np.nan, index=values.index)
    for group, idx in groups.groupby(groups).groups.items():
        z.loc[idx] = robust_z(
            values.loc[idx], ref[ref_groups == group], min_count, mad_floor
        )
    return z.to_numpy()


def segment_features(x1, y1, x2, y2, width, height):
    """
    Angle (degrees, image coordinates, left point first) and relative
    midpoint of a WL segment. Points are re-sorted left-to-right as in
    AntLandmarkDataset so predicted and true angles are comparable.
    NaN coordinates (no ground truth) give NaN features.
    """
    p = np.stack([x1, y1, x2, y2], axis=1).astype(float)
    swap = (p[:, 0] > p[:, 2]) | ((p[:, 0] == p[:, 2]) & (p[:, 1] > p[:, 3]))
    p[swap] = p[swap][:, [2, 3, 0, 1]]
    dx, dy = p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]
    return pd.DataFrame(
        {
            "angle_deg": np.degrees(np.arctan2(dy, dx)),
            "mid_x_rel": (p[:, 0] + p[:, 2]) / 2 / np.asarray(width, dtype=float),
            "mid_y_rel": (p[:, 1] + p[:, 3]) / 2 / np.asarray(height, dtype=float),
        }
    )


def add_availability(df):
    """
    has_ground_truth: annotated WL available (true_wl_mm not empty).
    scale_status: kept from val_errors.csv if present, otherwise "no_scale"
    where pred_wl_mm is empty and "accepted" elsewhere.
    """
    df["has_ground_truth"] = df["true_wl_mm"].notna()
    has_mm = df["pred_wl_mm"].notna()
    if "scale_status" not in df:
        df["scale_status"] = np.where(has_mm, "accepted", "no_scale")
    # never score A/B on a missing mm value, whatever the column says
    df.loc[~has_mm, "scale_status"] = "no_scale"
    return df


def wl_metrics(df):
    """WL_MAE_mm and WL_MAPE (%) against the evaluation ground truth."""
    df = df[df["true_wl_mm"].notna() & df["pred_wl_mm"].notna()]
    if len(df) == 0:
        return np.nan, np.nan
    err = (df["pred_wl_mm"] - df["true_wl_mm"]).abs()
    return err.mean(), (err / df["true_wl_mm"]).mean() * 100


# ----------------------------------------------------------------- checks


def check_reference_error(df, threshold, disagreement):
    """
    Check A. Annotated images whose mor_dig WL disagrees with the annotated
    WL (true_wl_mm) by more than `disagreement` are not scored. Images
    without ground truth cannot be guarded and are scored as is.
    """
    df["rel_err_ref"] = (df["pred_wl_mm"] - df["ref_wl_mm"]).abs() / df["ref_wl_mm"]
    df["ref_vs_true"] = (df["ref_wl_mm"] - df["true_wl_mm"]).abs() / df["true_wl_mm"]
    no_scale = df["pred_wl_mm"].isna()
    no_ref = df["ref_wl_mm"].isna()
    disagree = df["ref_vs_true"] > disagreement  # False when no ground truth
    df["check_A_status"] = np.select(
        [no_scale, no_ref, disagree],
        ["no_scale", "not_scored", "reference_disagreement"],
        "scored",
    )
    df["flag_A_ref_error"] = (df["check_A_status"] == "scored") & (
        df["rel_err_ref"] > threshold
    )
    return df


def check_length_vs_genus(df, mor_dig, z_thr, min_count, mad_floor):
    """Check B."""
    ref = mor_dig[mor_dig["TL"] > 0]
    ref_ratio = ref["WL"] / ref["TL"]
    ref_genus = ref["species"].map(genus_of)

    df["ratio_pred"] = df["pred_wl_mm"] / df["ref_tl_mm"]
    df["ratio_true"] = df["ref_wl_mm"] / df["ref_tl_mm"]
    df["z_ratio_pred"] = grouped_robust_z(
        df["ratio_pred"], df["genus"], ref_ratio, ref_genus, min_count, mad_floor
    )
    df["z_ratio_true"] = grouped_robust_z(
        df["ratio_true"], df["genus"], ref_ratio, ref_genus, min_count, mad_floor
    )
    scored = df["z_ratio_pred"].notna() & df["z_ratio_true"].notna()
    df["check_B_status"] = np.select(
        [df["pred_wl_mm"].isna(), scored], ["no_scale", "scored"], "not_scored"
    )
    df["flag_B_length_genus"] = (
        scored
        & (df["z_ratio_pred"].abs() > z_thr)
        & (df["z_ratio_true"].abs() <= z_thr)
    )
    return df


def load_reference_positions(mor_dig, annotations_path, images_dir):
    """Ground-truth segment features of every annotated image, with genus."""
    records, _ = load_annotations(annotations_path, images_dir)
    ref = pd.DataFrame(
        {
            "key": [strip_ext(r["image_name"]) for r in records],
            "width": [r["width"] for r in records],
            "height": [r["height"] for r in records],
        }
    )
    lm = np.array([r["landmarks_px"] for r in records], dtype=float)
    feats = segment_features(*lm.T, ref["width"], ref["height"])
    ref = pd.concat([ref, feats], axis=1)
    genus = mor_dig.assign(key=mor_dig["image"].map(strip_ext))
    genus["genus"] = genus["species"].map(genus_of)
    return ref.merge(genus[["key", "genus"]], on="key", how="left")


def check_position(df, ref, z_thr, min_count, min_coverage, mad_floor):
    """Check C. Falls back to global robust z if too few images get a genus z."""
    feats = segment_features(
        df["pred_x1"],
        df["pred_y1"],
        df["pred_x2"],
        df["pred_y2"],
        df["width"],
        df["height"],
    )
    true_feats = segment_features(
        df["true_x1"],
        df["true_y1"],
        df["true_x2"],
        df["true_y2"],
        df["width"],
        df["height"],
    )
    for name in POSITION_FEATURES:
        df[f"pred_{name}"] = feats[name].to_numpy()
        df[f"true_{name}"] = true_feats[name].to_numpy()

    by_genus = {
        name: grouped_robust_z(
            df[f"pred_{name}"],
            df["genus"],
            ref[name],
            ref["genus"],
            min_count,
            mad_floor,
        )
        for name in POSITION_FEATURES
    }
    genus_scored = np.all([np.isfinite(z) for z in by_genus.values()], axis=0)
    coverage = genus_scored.mean() if len(df) else 0.0

    if coverage >= min_coverage:
        mode = "genus"
        for name in POSITION_FEATURES:
            df[f"z_{name}"] = by_genus[name]
            df[f"z_true_{name}"] = grouped_robust_z(
                df[f"true_{name}"],
                df["genus"],
                ref[name],
                ref["genus"],
                min_count,
                mad_floor,
            )
        df["check_C_status"] = np.where(genus_scored, "genus", "not_scored")
    else:
        mode = "global"
        for name in POSITION_FEATURES:
            df[f"z_{name}"] = robust_z(
                df[f"pred_{name}"], ref[name], min_count, mad_floor
            )
            df[f"z_true_{name}"] = robust_z(
                df[f"true_{name}"], ref[name], min_count, mad_floor
            )
        scored = np.all([df[f"z_{n}"].notna() for n in POSITION_FEATURES], axis=0)
        df["check_C_status"] = np.where(scored, "global", "not_scored")

    # same rule as check B: an outlying prediction counts only if the true
    # segment is not itself an outlier (unusual framing, not a model error).
    # Without ground truth the z_true_* are NaN and the rule is skipped.
    z_cols = [f"z_{n}" for n in POSITION_FEATURES]
    true_cols = [f"z_true_{n}" for n in POSITION_FEATURES]
    df["pred_position_outlier"] = (df[z_cols].abs() > z_thr).any(axis=1)
    df["true_position_outlier"] = df["has_ground_truth"] & (
        df[true_cols].abs() > z_thr
    ).any(axis=1)
    df["flag_C_position"] = df["pred_position_outlier"] & ~df["true_position_outlier"]
    return df, mode, coverage


def check_fold_spread(df, z_thr, min_count, mad_floor):
    """
    Check D. Robust z of `fold_spread_px` against all images of the file;
    only large disagreement (z > threshold) is flagged.
    """
    if "fold_spread_px" not in df:
        df["z_fold_spread"] = np.nan
        df["check_D_status"] = "not_available"
        df["flag_D_fold_spread"] = False
        return df
    spread = df["fold_spread_px"].to_numpy(dtype=float)
    df["z_fold_spread"] = robust_z(spread, spread, min_count, mad_floor)
    df["check_D_status"] = np.where(df["z_fold_spread"].notna(), "scored", "not_scored")
    df["flag_D_fold_spread"] = df["z_fold_spread"] > z_thr
    return df


def combine_flags(df):
    """checks_fired ("AC", "-"), n_checks and flag_any."""
    cols = list(FLAGS.values())
    df[cols] = df[cols].fillna(False).astype(bool)
    df["checks_fired"] = [
        "".join(k for k, col in FLAGS.items() if row[col]) or "-"
        for _, row in df.iterrows()
    ]
    df["n_checks"] = df[cols].sum(axis=1)
    df["flag_any"] = df["n_checks"] > 0
    return df


def add_flag_level(df, ratio_high=5.0, ratio_low=0.3):
    """
    flag_level per image, in priority order:
      scale_error  pred / mor_dig WL ratio > ratio_high or < ratio_low, and
                   neither pixel-space check (C, D) fired
      high         >= 2 checks fired
      review       exactly 1 check fired
      ok           no check fired
    """
    df["wl_ratio_ref"] = df["pred_wl_mm"] / df["ref_wl_mm"]
    off_scale = (df["wl_ratio_ref"] > ratio_high) | (df["wl_ratio_ref"] < ratio_low)
    pixels_ok = ~(df["flag_C_position"] | df["flag_D_fold_spread"])
    df["flag_level"] = np.select(
        [off_scale & pixels_ok, df["n_checks"] >= 2, df["n_checks"] == 1],
        ["scale_error", "high", "review"],
        "ok",
    )
    return df


def scale_error_table(df, scales=None):
    """
    scale_error rows for the scale-extraction step. implied_px_per_mm is the
    scale that would make the predicted WL equal mor_dig WL.
    """
    out = df[df["flag_level"] == "scale_error"].copy()
    pred_wl_px = np.hypot(
        out["pred_x2"] - out["pred_x1"], out["pred_y2"] - out["pred_y1"]
    )
    out["pred_wl_px"] = pred_wl_px
    out["implied_px_per_mm"] = pred_wl_px / out["ref_wl_mm"]
    cols = [
        "image",
        "species",
        "genus",
        "pred_wl_px",
        "px_per_mm",
        "implied_px_per_mm",
        "pred_wl_mm",
        "ref_wl_mm",
        "wl_ratio_ref",
        "checks_fired",
    ]
    out = out[[c for c in cols if c in out]]
    if scales is not None:
        extra = [
            c for c in ["legend_raw", "scale_mm", "len_px", "source"] if c in scales
        ]
        out = out.merge(scales[["image", *extra]], on="image", how="left")
    return out.sort_values("wl_ratio_ref", ascending=False)


def rank_flagged(df):
    """Flagged rows, most checks first, then by the largest available error."""
    keys = [
        c
        for c in ["n_checks", "abs_wl_err_mm", "rel_err_ref", "z_fold_spread"]
        if c in df
    ]
    return df[df["flag_any"]].sort_values(keys, ascending=False, na_position="last")


# ----------------------------------------------------------------- output


def plot_examples(df, images_dir, out_path, max_n=12):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    flagged = rank_flagged(df).head(max_n)
    if flagged.empty:
        return False
    fold_cols = sorted(
        {c[: c.index("_")] for c in df.columns if re.match(r"fold\d+_x1$", c)}
    )

    ncols = min(4, len(flagged))
    nrows = int(np.ceil(len(flagged) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.6 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, row in zip(axes, flagged.itertuples(index=False)):
        with Image.open(Path(images_dir) / row.image) as img:
            ax.imshow(img.convert("RGB"))
        if row.has_ground_truth:
            ax.plot(
                [row.true_x1, row.true_x2],
                [row.true_y1, row.true_y2],
                "o-",
                color="limegreen",
                lw=2,
                ms=5,
                label="true",
            )
        for k, fold in enumerate(fold_cols):
            ax.scatter(
                [getattr(row, f"{fold}_x1"), getattr(row, f"{fold}_x2")],
                [getattr(row, f"{fold}_y1"), getattr(row, f"{fold}_y2")],
                s=8,
                color="yellow",
                edgecolors="black",
                linewidths=0.3,
                zorder=3,
                label="folds" if k == 0 else None,
            )
        ax.plot(
            [row.pred_x1, row.pred_x2],
            [row.pred_y1, row.pred_y2],
            "o-",
            color="red",
            lw=2,
            ms=5,
            label="pred",
        )
        if row.has_ground_truth:
            err = f"err {row.ape_pct:.1f}%"
        elif np.isfinite(row.pred_wl_mm):
            err = f"WL pred {row.pred_wl_mm:.2f} / mor_dig {row.ref_wl_mm:.2f} mm"
        else:
            err = f"no_scale | mor_dig WL {row.ref_wl_mm:.2f} mm"
        ax.set_title(
            f"{row.image}\n{row.genus} | checks {row.checks_fired} | {err}",
            fontsize=8,
        )
        ax.axis("off")
    for ax in axes[len(flagged) :]:
        ax.axis("off")
    axes[0].legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return True


def status_table(df):
    """Markdown table: per check, number of images per status and flagged."""
    statuses = [
        "scored",
        "genus",
        "global",
        "reference_disagreement",
        "not_scored",
        "no_scale",
        "not_available",
    ]
    lines = [
        "| check | " + " | ".join(statuses) + " | flagged |",
        "|---" * (len(statuses) + 2) + "|",
    ]
    for key, flag in FLAGS.items():
        counts = df[f"check_{key}_status"].value_counts()
        cells = [str(counts.get(s, 0)) for s in statuses]
        lines.append(f"| {key} | " + " | ".join(cells) + f" | {df[flag].sum()} |")
    return "\n".join(lines)


def main(args):
    analysis_dir = ROOT / args.analysis_root / args.model
    errors = pd.read_csv(analysis_dir / "val_errors.csv")
    mor_dig = pd.read_csv(ROOT / args.mor_dig)
    images_dir = ROOT / args.images_dir
    print(
        f"model: {args.model} | {len(errors)} predictions | "
        f"mor_dig: {len(mor_dig)} rows"
    )

    df = merge_with_mor_dig(errors, mor_dig)
    df = add_availability(df)
    unmatched = df["ref_wl_mm"].isna()
    if unmatched.any():
        print(
            f"WARNING: {unmatched.sum()} predictions not found in mor_dig: "
            f"{df.loc[unmatched, 'image'].tolist()[:20]}"
        )
    has_gt = df["has_ground_truth"]
    print(
        f"ground truth: {has_gt.sum()} / {len(df)} images | "
        f"scale_status: {df['scale_status'].value_counts().to_dict()}"
    )

    # is mor_dig a valid reference? compare with the evaluation ground truth
    if has_gt.any():
        diff_pct = (df["ref_wl_mm"] - df["true_wl_mm"]).abs() / df["true_wl_mm"] * 100
        print(
            f"\nmor_dig.WL vs true_wl_mm: median |diff| {diff_pct.median():.2f}%, "
            f"90th pct {diff_pct.quantile(0.9):.2f}%, max {diff_pct.max():.2f}% "
            f"({(diff_pct > 5).sum()} images > 5%)"
        )

    df = check_reference_error(df, args.rel_err_threshold, args.ref_disagreement)
    df = check_length_vs_genus(
        df, mor_dig, args.z_threshold, args.min_genus_size, args.mad_floor
    )
    ref_pos = load_reference_positions(mor_dig, ROOT / args.annotations, images_dir)
    df, c_mode, c_cov = check_position(
        df,
        ref_pos,
        args.z_threshold,
        args.min_genus_size,
        args.min_genus_coverage,
        args.mad_floor,
    )
    df = check_fold_spread(df, args.z_threshold, args.min_genus_size, args.mad_floor)
    df = combine_flags(df)
    df = add_flag_level(df, args.scale_ratio_high, args.scale_ratio_low)

    out_csv = analysis_dir / "outliers.csv"
    keep = [
        "image",
        "species",
        "genus",
        "width",
        "height",
        "has_ground_truth",
        "scale_status",
        "true_x1",
        "true_y1",
        "true_x2",
        "true_y2",
        "pred_x1",
        "pred_y1",
        "pred_x2",
        "pred_y2",
        "true_wl_mm",
        "ref_wl_mm",
        "pred_wl_mm",
        "ref_tl_mm",
        "abs_wl_err_mm",
        "ape_pct",
        "rel_err_ref",
        "ref_vs_true",
        "check_A_status",
        "ratio_pred",
        "ratio_true",
        "z_ratio_pred",
        "z_ratio_true",
        "check_B_status",
        *[f"pred_{n}" for n in POSITION_FEATURES],
        *[f"z_{n}" for n in POSITION_FEATURES],
        "check_C_status",
        *[f"z_true_{n}" for n in POSITION_FEATURES],
        "pred_position_outlier",
        "true_position_outlier",
        "fold_spread_px",
        "z_fold_spread",
        "check_D_status",
        *FLAGS.values(),
        "checks_fired",
        "n_checks",
        "flag_any",
        "wl_ratio_ref",
        "flag_level",
    ]
    df[[c for c in keep if c in df]].to_csv(out_csv, index=False)

    # ---- summary
    n = len(df)
    a_status = df["check_A_status"]
    disagree = a_status == "reference_disagreement"
    unguarded = (a_status == "scored") & ~has_gt
    print(
        f"\nCheck A (|pred - mor_dig WL| / WL > {args.rel_err_threshold:.0%}): "
        f"{df['flag_A_ref_error'].sum()} / {(a_status == 'scored').sum()} scored"
    )
    if has_gt.any():
        print(
            f"  reference_disagreement (|mor_dig WL - true WL| / true WL > "
            f"{args.ref_disagreement:.0%}): {disagree.sum()} images skipped, "
            f"{(disagree & (df['rel_err_ref'] > args.rel_err_threshold)).sum()} of "
            f"which would have been flagged"
        )
    if unguarded.any():
        print(
            f"  NOTE: {unguarded.sum()} scored images have no ground truth, so no "
            f"reference_disagreement guard is possible: a flag may come from a "
            f"wrong mor_dig WL (or a wrong automatic scale) rather than the model"
        )
    print(f"Robust z: MAD floored at {args.mad_floor} * |median|")
    print(
        f"Check B (WL/TL vs genus, |z| > {args.z_threshold}): "
        f"{df['flag_B_length_genus'].sum()} flagged; "
        f"{(df['z_ratio_true'].abs() > args.z_threshold).sum()} images have an "
        f"outlying mor_dig WL/TL (real odd ants, never flagged)"
    )
    if c_mode == "global":
        print(
            f"Check C: only {c_cov:.0%} of images have a genus with >= "
            f"{args.min_genus_size} annotated images (need "
            f"{args.min_genus_coverage:.0%}) -> FALLBACK to global robust z"
        )
    c_scored = df["check_C_status"] != "not_scored"
    print(
        f"Check C (angle / midpoint vs {c_mode}, |z| > {args.z_threshold}): "
        f"{df['flag_C_position'].sum()} flagged; "
        f"{(df['pred_position_outlier'] & df['true_position_outlier']).sum()} "
        f"outlying predictions not flagged because the TRUE segment is an "
        f"outlier too; true-position rule skipped for "
        f"{(c_scored & ~has_gt).sum()} scored images without ground truth"
    )
    if (df["check_D_status"] != "not_available").any():
        q = df["fold_spread_px"].quantile([0.5, 0.9])
        print(
            f"Check D (fold spread, robust z > {args.z_threshold}): "
            f"{df['flag_D_fold_spread'].sum()} flagged "
            f"(spread median {q[0.5]:.1f} px, 90th pct {q[0.9]:.1f} px)"
        )
    print(f"\n{status_table(df)}")
    print(
        f"\nAny check: {df['flag_any'].sum()} / {n} | by number of checks: "
        f"{df['n_checks'].value_counts().sort_index().to_dict()}"
    )
    levels = df["flag_level"].value_counts()
    print(
        f"\nflag_level (scale_error: pred / mor_dig WL > {args.scale_ratio_high:g} "
        f"or < {args.scale_ratio_low:g}, C and D not fired):"
    )
    print("| level | n |\n|---|---|")
    for level in ["scale_error", "high", "review", "ok"]:
        print(f"| {level} | {levels.get(level, 0)} |")

    print("\n| subset | n | WL_MAE_mm | WL_MAPE | median |pred - mor_dig| / mor_dig |")
    print("|---|---|---|---|---|")
    for name, sub in [
        ("all", df),
        ("unflagged", df[~df["flag_any"]]),
        ("flagged", df[df["flag_any"]]),
    ]:
        mae, mape = wl_metrics(sub)
        gt = f"{mae:.4f} | {mape:.2f}%" if np.isfinite(mae) else "n/a | n/a"
        print(
            f"| {name} | {len(sub)} | {gt} | "
            f"{sub['rel_err_ref'].median() * 100:.2f}% |"
        )

    flagged = rank_flagged(df)
    if len(flagged):
        shown = flagged.head(args.max_listed)
        print(f"\nFlagged images ({len(shown)} of {len(flagged)}, most checks first):")
        cols = [
            "image",
            "genus",
            "checks_fired",
            "scale_status",
            "ape_pct",
            "rel_err_ref",
            "z_ratio_pred",
            "z_ratio_true",
            "z_fold_spread",
        ]
        print(shown[cols].to_string(index=False, float_format="%.2f"))

    out_png = analysis_dir / "outliers_examples.png"
    if plot_examples(df, images_dir, out_png, args.max_examples):
        print(f"\nSaved {out_png}")
    scales_path = ROOT / args.scales
    scales = pd.read_csv(scales_path) if scales_path.exists() else None
    scale_errors = scale_error_table(df, scales)
    out_scale = analysis_dir / "scale_errors.csv"
    scale_errors.to_csv(out_scale, index=False)
    print(f"Saved {out_csv}")
    print(f"Saved {out_scale} ({len(scale_errors)} images)")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default="landmarks_resnet34_geomaug_s1")
    parser.add_argument(
        "--analysis-root",
        default="outputs/analysis",
        help="folder holding <model>/val_errors.csv; outputs are written there",
    )
    parser.add_argument(
        "--rel-err-threshold",
        type=float,
        default=0.20,
        help="check A: relative WL error vs mor_dig",
    )
    parser.add_argument(
        "--ref-disagreement",
        type=float,
        default=0.10,
        help="check A: skip images where |mor_dig WL - true WL| "
        "/ true WL exceeds this",
    )
    parser.add_argument(
        "--mad-floor",
        type=float,
        default=0.02,
        help="robust z: MAD = max(MAD, mad_floor * |median|)",
    )
    parser.add_argument(
        "--z-threshold",
        type=float,
        default=3.5,
        help="checks B, C and D: |robust z| above this is an outlier",
    )
    parser.add_argument(
        "--min-genus-size",
        type=int,
        default=5,
        help="genera with fewer reference rows are not scored",
    )
    parser.add_argument(
        "--min-genus-coverage",
        type=float,
        default=0.5,
        help="check C: fraction of images that must get a genus "
        "z-score, otherwise use a global reference",
    )
    parser.add_argument("--max-examples", type=int, default=12)
    parser.add_argument(
        "--max-listed", type=int, default=30, help="flagged images printed"
    )
    parser.add_argument(
        "--scale-ratio-high",
        type=float,
        default=5.0,
        help="flag_level scale_error: pred / mor_dig WL above this",
    )
    parser.add_argument(
        "--scale-ratio-low",
        type=float,
        default=0.3,
        help="flag_level scale_error: pred / mor_dig WL below this",
    )
    parser.add_argument(
        "--scales",
        default="data/scale_auto.csv",
        help="scale export whose OCR columns are added to scale_errors.csv",
    )
    parser.add_argument("--mor-dig", default="data/mor_dig.csv")
    parser.add_argument("--annotations", default="data/WL_digitalized.csv")
    parser.add_argument("--images-dir", default="data/images/original")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
