"""
Flag landmark predictions whose error looks too large (teacher feedback:
"if a species is an outlier compared to the others, we could remove it").

Three independent checks on outputs/analysis/<model>/val_errors.csv:

A. Reference error: |pred WL - mor_dig WL| / mor_dig WL above a threshold.
   Skipped ("reference_disagreement") when mor_dig WL itself differs from the
   annotated WL by more than --ref-disagreement, since mor_dig is then not a
   trustworthy ruler for that image.
B. Length vs genus: predicted WL/TL is a robust outlier within its genus
   while the ground-truth WL/TL is not (a genuinely odd ant is not blamed on
   the model). Reference: all mor_dig rows of the genus.
C. Position vs genus: angle or midpoint of the predicted WL segment is a
   robust outlier compared with ground-truth landmarks of the genus
   (data/WL_digitalized.csv), or of all images if too few genera qualify,
   while the true segment is not (unusual framing is not blamed on the model).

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


def wl_metrics(df):
    """WL_MAE_mm and WL_MAPE (%) against the evaluation ground truth."""
    if len(df) == 0:
        return np.nan, np.nan
    err = (df["pred_wl_mm"] - df["true_wl_mm"]).abs()
    return err.mean(), (err / df["true_wl_mm"]).mean() * 100


# ----------------------------------------------------------------- checks


def check_reference_error(df, threshold, disagreement):
    """
    Check A. Images whose mor_dig WL disagrees with the annotated WL
    (true_wl_mm) by more than `disagreement` are not scored.
    """
    df["rel_err_ref"] = (df["pred_wl_mm"] - df["ref_wl_mm"]).abs() / df["ref_wl_mm"]
    df["ref_vs_true"] = (df["ref_wl_mm"] - df["true_wl_mm"]).abs() / df["true_wl_mm"]
    has_ref = df["rel_err_ref"].notna()
    disagree = has_ref & (df["ref_vs_true"] > disagreement)
    df["check_A_status"] = np.select(
        [~has_ref, disagree], ["not_scored", "reference_disagreement"], "scored"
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
    df["check_B_status"] = np.where(scored, "scored", "not_scored")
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
    # segment is not itself an outlier (unusual framing, not a model error)
    z_cols = [f"z_{n}" for n in POSITION_FEATURES]
    true_cols = [f"z_true_{n}" for n in POSITION_FEATURES]
    df["pred_position_outlier"] = (df[z_cols].abs() > z_thr).any(axis=1)
    df["true_position_outlier"] = (df[true_cols].abs() > z_thr).any(axis=1)
    df["flag_C_position"] = df["pred_position_outlier"] & ~df["true_position_outlier"]
    return df, mode, coverage


# ----------------------------------------------------------------- output


def plot_examples(df, images_dir, out_path, max_n=12):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    flagged = df[df["flag_any"]].sort_values("abs_wl_err_mm", ascending=False)
    flagged = flagged.head(max_n)
    if flagged.empty:
        return False

    ncols = min(4, len(flagged))
    nrows = int(np.ceil(len(flagged) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.6 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, row in zip(axes, flagged.itertuples(index=False)):
        with Image.open(Path(images_dir) / row.image) as img:
            ax.imshow(img.convert("RGB"))
        ax.plot(
            [row.true_x1, row.true_x2],
            [row.true_y1, row.true_y2],
            "o-",
            color="limegreen",
            lw=2,
            ms=5,
            label="true",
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
        ax.set_title(
            f"{row.image}\n{row.genus} | checks {row.checks_fired} | "
            f"err {row.ape_pct:.1f}%",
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


def main(args):
    analysis_dir = ROOT / "outputs" / "analysis" / args.model
    errors = pd.read_csv(analysis_dir / "val_errors.csv")
    mor_dig = pd.read_csv(ROOT / args.mor_dig)
    images_dir = ROOT / args.images_dir
    print(
        f"model: {args.model} | {len(errors)} predictions | "
        f"mor_dig: {len(mor_dig)} rows"
    )

    df = merge_with_mor_dig(errors, mor_dig)
    unmatched = df["ref_wl_mm"].isna()
    if unmatched.any():
        print(
            f"WARNING: {unmatched.sum()} predictions not found in mor_dig: "
            f"{df.loc[unmatched, 'image'].tolist()}"
        )

    # is mor_dig a valid reference? compare with the evaluation ground truth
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

    flags = {
        "A": "flag_A_ref_error",
        "B": "flag_B_length_genus",
        "C": "flag_C_position",
    }
    df["checks_fired"] = [
        "".join(k for k, col in flags.items() if row[col]) or "-"
        for _, row in df.iterrows()
    ]
    df["flag_any"] = df[list(flags.values())].any(axis=1)

    out_csv = analysis_dir / "outliers.csv"
    keep = [
        "image",
        "species",
        "genus",
        "width",
        "height",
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
        *flags.values(),
        "checks_fired",
        "flag_any",
    ]
    df[keep].to_csv(out_csv, index=False)

    # ---- summary
    n = len(df)
    n_b = (df["check_B_status"] == "scored").sum()
    n_c = (df["check_C_status"] != "not_scored").sum()
    a_status = df["check_A_status"]
    n_a = (a_status == "scored").sum()
    disagree = a_status == "reference_disagreement"
    print(
        f"\nCheck A (|pred - mor_dig WL| / WL > {args.rel_err_threshold:.0%}): "
        f"{df['flag_A_ref_error'].sum()} / {n_a} scored"
    )
    print(
        f"  reference_disagreement (|mor_dig WL - true WL| / true WL > "
        f"{args.ref_disagreement:.0%}): {disagree.sum()} images skipped, "
        f"{(disagree & (df['rel_err_ref'] > args.rel_err_threshold)).sum()} of "
        f"which would have been flagged; not_scored (no mor_dig row): "
        f"{(a_status == 'not_scored').sum()}"
    )
    print(f"Robust z: MAD floored at {args.mad_floor} * |median|")
    print(
        f"Check B (WL/TL vs genus, |z| > {args.z_threshold}): "
        f"{df['flag_B_length_genus'].sum()} / {n_b} scored "
        f"({n - n_b} not_scored: genus < {args.min_genus_size} rows or floored MAD = 0); "
        f"{(df['z_ratio_true'].abs() > args.z_threshold).sum()} images have an "
        f"outlying ground-truth WL/TL (real odd ants, never flagged)"
    )
    if c_mode == "global":
        print(
            f"Check C: only {c_cov:.0%} of images have a genus with >= "
            f"{args.min_genus_size} annotated images (need "
            f"{args.min_genus_coverage:.0%}) -> FALLBACK to global robust z"
        )
    print(
        f"Check C (angle / midpoint vs {c_mode}, |z| > {args.z_threshold}): "
        f"{df['flag_C_position'].sum()} / {n_c} scored; "
        f"{(df['pred_position_outlier'] & df['true_position_outlier']).sum()} "
        f"outlying predictions not flagged because the TRUE segment is an "
        f"outlier too (framing, not model error)"
    )
    print(f"Any check: {df['flag_any'].sum()} / {n}")

    print("\n| subset | n | WL_MAE_mm | WL_MAPE |")
    print("|---|---|---|---|")
    for name, sub in [
        ("all", df),
        ("unflagged", df[~df["flag_any"]]),
        ("flagged", df[df["flag_any"]]),
    ]:
        mae, mape = wl_metrics(sub)
        print(f"| {name} | {len(sub)} | {mae:.4f} | {mape:.2f}% |")

    flagged = df[df["flag_any"]].sort_values("abs_wl_err_mm", ascending=False)
    if len(flagged):
        print("\nFlagged images:")
        print(
            flagged[
                [
                    "image",
                    "genus",
                    "checks_fired",
                    "ape_pct",
                    "rel_err_ref",
                    "z_ratio_pred",
                    "z_ratio_true",
                    "true_position_outlier",
                ]
            ].to_string(index=False, float_format="%.2f")
        )

    out_png = analysis_dir / "outliers_examples.png"
    if plot_examples(df, images_dir, out_png, args.max_examples):
        print(f"\nSaved {out_png.relative_to(ROOT)}")
    print(f"Saved {out_csv.relative_to(ROOT)}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default="landmarks_resnet34_geomaug_s1")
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
        help="checks B and C: |robust z| above this is an outlier",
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
    parser.add_argument("--mor-dig", default="data/mor_dig.csv")
    parser.add_argument("--annotations", default="data/WL_digitalized.csv")
    parser.add_argument("--images-dir", default="data/images/original")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
