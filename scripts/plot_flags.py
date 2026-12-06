"""
Plotting and table helpers for the flagging notebooks:
notebooks/09_flag_new_images.ipynb (images not in mor_dig.csv) and, in the
second part of this file, notebooks/08_outlier_detection.ipynb
(scripts/flag_outliers.py on the CV models). Images are downscaled to at
most 800 px.
"""

import numpy as np
from PIL import Image

COORDS = ("x1", "y1", "x2", "y2")


def load_rgb(path, max_side=800):
    """RGB array with its longest side <= max_side, and the scale applied."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        scale = min(1.0, max_side / max(im.size))
        if scale < 1:
            im = im.resize((round(im.width * scale), round(im.height * scale)))
        return np.asarray(im), scale


def draw_segment(ax, p, color, label=None, lw=2, ms=5, **kw):
    ax.plot(
        [p[0], p[2]],
        [p[1], p[3]],
        color=color,
        lw=lw,
        marker="o",
        ms=ms,
        label=label,
        **kw,
    )


def plot_folds(ax, img, scale, row):
    """Image with the fold predictions of a flags.csv row and their median."""
    ax.imshow(img)
    for i in range(int(row["n_models"])):
        p = np.array([row[f"fold{i}_{c}"] for c in COORDS]) * scale
        draw_segment(ax, p, f"C{i}", f"fold {i}", lw=1, ms=4)
    median = np.array([row[f"pred_{c}"] for c in COORDS]) * scale
    draw_segment(ax, median, "white", "median", lw=1.5, ms=3, ls=":")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_axis_off()


def oriented_box(mask):
    """Corners of the oriented bounding box whose long side is the body length."""
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], axis=1).astype(float)
    centre = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - centre, full_matrices=False)
    proj = (pts - centre) @ vt.T
    lo, hi = proj.min(axis=0), proj.max(axis=0)
    corners = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    return corners @ vt + centre


def plot_mask(ax, img, scale, mask, row):
    """Mask overlay, its oriented box (body length) and the predicted WL segment."""
    from matplotlib.patches import Polygon

    small = Image.fromarray(mask.astype(np.uint8)).resize(
        img.shape[1::-1], Image.NEAREST
    )
    small = np.asarray(small) > 0
    ax.imshow(img)
    ax.imshow(
        np.ma.masked_where(~small, small),
        cmap="autumn",
        alpha=0.45,
        interpolation="nearest",
    )
    ax.add_patch(
        Polygon(
            oriented_box(mask) * scale, closed=True, fill=False, color="#2c7bb6", lw=2
        )
    )
    draw_segment(
        ax,
        np.array([row[f"pred_{c}"] for c in COORDS]) * scale,
        "#d7191c",
        "predicted WL",
    )
    ax.legend(fontsize=7, loc="lower right")
    ax.set_axis_off()


def wl_boxplot(ax, wl, genus, n=10):
    """Boxplot of WL (mm) for the n genera with the most images."""
    top = genus.value_counts().head(n).index
    ax.boxplot([wl[genus == g] for g in top], vert=False, flierprops={"ms": 2})
    ax.set_yticks(
        range(1, len(top) + 1), [f"{g} ({(genus == g).sum()})" for g in top], fontsize=8
    )
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("mor_dig WL (mm, log scale)")


# ------------------------------------------------------------------------
# notebooks/08_outlier_detection.ipynb (scripts/flag_outliers.py, images in
# mor_dig.csv): data loading, tables and figures for ResNet-34 vs Heatmap.

LEVELS = ["scale_error", "high", "review", "ok"]
# model name -> (annotated out-of-fold folder, unannotated ensemble folder)
RUNS = {
    "ResNet-34": ("cv_resnet34_oof", "unlabeled_cv_ensemble"),
    "Heatmap": ("cv_heatmap_oof", "unlabeled_cv_heatmap_ensemble"),
}
COLORS = {"ResNet-34": "#d7191c", "Heatmap": "#2c7bb6"}
TRUE_COLOR = "#1a9641"


def level_counts(df):
    return df["flag_level"].value_counts().reindex(LEVELS, fill_value=0)


def load_results(root):
    """mor_dig (with genus) and, per model, outliers.csv / val_errors.csv tables."""
    import pandas as pd

    from scripts.flag_outliers import genus_of

    analysis = root / "outputs" / "analysis"
    mor_dig = pd.read_csv(root / "data" / "mor_dig.csv")
    mor_dig["genus"] = mor_dig["species"].map(genus_of)
    oof = {m: pd.read_csv(analysis / a / "outliers.csv") for m, (a, _) in RUNS.items()}
    unl = {m: pd.read_csv(analysis / u / "outliers.csv") for m, (_, u) in RUNS.items()}
    val = {
        m: pd.read_csv(analysis / a / "val_errors.csv") for m, (a, _) in RUNS.items()
    }
    return mor_dig, oof, unl, val


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png", dpi=150, bbox_inches="tight")


def plot_genus_counts(ax, genus, n=20):
    counts = genus.value_counts().head(n)[::-1]
    ax.barh(counts.index, counts.values, color="#4c72b0")
    ax.set(xlabel="Images in mor_dig", title=f"{n} largest genera")
    ax.spines[["top", "right"]].set_visible(False)


def feature_cv(mor_dig, min_genus_size):
    """Within-genus CV (%) of WL, WL/HL and WL/TL over genera with enough images."""
    import pandas as pd

    feat = mor_dig[mor_dig["TL"] > 0].copy()
    feat["WL/HL"] = feat["WL"] / feat["HL"]
    feat["WL/TL"] = feat["WL"] / feat["TL"]
    counts = mor_dig["genus"].value_counts()
    big = counts[counts >= min_genus_size].index
    cv = (
        feat[feat["genus"].isin(big)]
        .groupby("genus")[["WL", "WL/HL", "WL/TL"]]
        .agg(lambda s: s.std() / s.mean())
    )
    table = pd.DataFrame(
        {
            "median CV": cv.median(),
            "mean CV": cv.mean(),
            "90th pct CV": cv.quantile(0.9),
        }
    ).T
    return table * 100, len(cv)


def plot_mor_dig_vs_annotation(ax, df, band):
    """mor_dig WL against annotated WL, points outside +-band in red."""
    outside = (df["ref_wl_mm"] - df["true_wl_mm"]).abs() / df["true_wl_mm"] > band
    lim = np.array([0, max(df.true_wl_mm.max(), df.ref_wl_mm.max()) * 1.05])
    ax.fill_between(
        lim,
        lim * (1 - band),
        lim * (1 + band),
        color="#4c72b0",
        alpha=0.12,
        label=f"±{band:.0%}",
    )
    ax.plot(lim, lim, color="gray", ls="--", lw=1)
    ax.scatter(
        df.true_wl_mm[~outside],
        df.ref_wl_mm[~outside],
        s=10,
        color="#4c72b0",
        alpha=0.6,
        label="inside",
    )
    ax.scatter(
        df.true_wl_mm[outside],
        df.ref_wl_mm[outside],
        s=22,
        color="#d7191c",
        label="outside",
    )
    ax.set(
        xlim=lim,
        ylim=lim,
        aspect="equal",
        xlabel="Annotated WL (mm)",
        ylabel="mor_dig WL (mm)",
        title="mor_dig vs our annotations",
    )
    ax.legend(loc="upper left")


def check_row(
    name,
    value,
    reference,
    ref_values=None,
    args=None,
    saved=None,
    fired=None,
    threshold=None,
    rel_to=None,
):
    """
    One check of flag_outliers.py as a table row. With `ref_values`: robust z
    of `value` (fo.robust_z) and the floored MAD it uses. With `rel_to`:
    relative error |value - rel_to| / rel_to (check A). The result is
    asserted equal to the value saved in outliers.csv (`saved`).
    """
    import pandas as pd

    from scripts.flag_outliers import robust_z

    row = {
        "value": value,
        "reference": reference,
        "n": np.nan,
        "median": np.nan,
        "MAD": np.nan,
        "z / rel. error": np.nan,
        "threshold": threshold,
    }
    if ref_values is not None:
        ref = np.asarray(ref_values, dtype=float)
        ref = ref[np.isfinite(ref)]
        med = np.median(ref)
        row.update(
            n=len(ref),
            median=med,
            MAD=max(np.median(np.abs(ref - med)), args.mad_floor * abs(med)),
        )
        row["z / rel. error"] = robust_z(
            [value], ref, args.min_genus_size, args.mad_floor
        )[0]
    elif rel_to is not None:
        row.update(
            n=1, median=rel_to, **{"z / rel. error": abs(value - rel_to) / rel_to}
        )
    if saved is not None:
        assert np.isclose(row["z / rel. error"], saved, equal_nan=True), (
            name,
            row,
            saved,
        )
    row["fired"] = "-" if fired is None else ("yes" if fired else "no")
    return pd.DataFrame(row, index=[name])


def plot_segments(ax, image_path, segments, max_side=800):
    """Image with labelled segments: {label: ([x1, y1, x2, y2], color)}."""
    img, scale = load_rgb(image_path, max_side)
    ax.imshow(img)
    for label, (p, color) in segments.items():
        draw_segment(ax, np.asarray(p, dtype=float) * scale, color, label)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_axis_off()


def annotated_summary(a, v):
    """Column of the side-by-side results table for one model."""
    from scripts.flag_outliers import wl_metrics

    mae, mape = wl_metrics(a)
    mae_u, _ = wl_metrics(a[~a.flag_any])
    lv = level_counts(a)
    err20, err10 = a.ape_pct > 20, a.ape_pct > 10
    return {
        "images": len(a),
        "WL MAE (mm)": f"{mae:.4f}",
        "WL MAPE (%)": f"{mape:.2f}",
        "endpoint error (px)": f"{v.landmark_err_px.mean():.1f}",
        "max WL error (%)": f"{a.ape_pct.max():.1f}",
        "flagged (any check)": int(a.flag_any.sum()),
        "high / review / scale_error": f"{lv['high']} / {lv['review']} / {lv['scale_error']}",
        "checks fired": str(a.loc[a.flag_any, "checks_fired"].value_counts().to_dict()),
        "error > 20%: flagged / n": f"{(err20 & a.flag_any).sum()} / {err20.sum()}",
        "error > 10%: flagged / n": f"{(err10 & a.flag_any).sum()} / {err10.sum()}",
        "false alarms (flagged, error < 5%)": int((a.flag_any & (a.ape_pct < 5)).sum()),
        "WL MAE unflagged (mm)": f"{mae_u:.4f}",
    }


def plot_error_flagged(axes, oof, threshold_pct, seed=0):
    """Per model: WL error of unflagged vs flagged images (strip + box), shared x."""
    rng = np.random.default_rng(seed)
    for ax, (m, a) in zip(axes, oof.items()):
        groups = [
            ("unflagged", a[~a.flag_any], "#9e9e9e"),
            ("flagged", a[a.flag_any], COLORS[m]),
        ]
        for y, (_, sub, color) in enumerate(groups):
            ax.scatter(
                sub.ape_pct,
                y + rng.uniform(-0.18, 0.18, len(sub)),
                s=14,
                alpha=0.6,
                color=color,
            )
            if len(sub):
                ax.boxplot(
                    sub.ape_pct,
                    positions=[y],
                    orientation="horizontal",
                    widths=0.5,
                    showfliers=False,
                )
        ax.set_yticks([0, 1], ["unflagged", "flagged"])
        ax.axvline(threshold_pct, color="gray", ls="--", lw=1)
        ax.set(
            xlabel="Absolute WL error vs annotation (%)",
            title=f"{m}: {a.flag_any.sum()} flagged / {len(a)}",
        )
        ax.spines[["top", "right"]].set_visible(False)


def signed_error(v):
    return (v.pred_wl_mm - v.true_wl_mm) / v.true_wl_mm * 100


def failure_table(notes, oof, val):
    """Signed WL error, level and checks of both models for the images of `notes`."""
    import pandas as pd

    rows = {}
    for image, note in notes.items():
        row = {"species": oof["Heatmap"].set_index("image").loc[image, "species"]}
        for m in RUNS:
            v = val[m].set_index("image").loc[image]
            o = oof[m].set_index("image").loc[image]
            row[f"{m} error (%)"] = signed_error(v)
            row[f"{m} level"] = f"{o.flag_level} ({o.checks_fired})"
        row["comment"] = note
        rows[image] = row
    return pd.DataFrame(rows).T


def failure_grid(fig_axes, notes, val, images_dir):
    """Annotation (green) and both models' segments on each image of `notes`."""
    for ax, image in zip(fig_axes, notes):
        rows = {m: val[m].set_index("image").loc[image] for m in RUNS}
        truth = rows["ResNet-34"]
        segments = {"true": ([truth[f"true_{c}"] for c in COORDS], TRUE_COLOR)}
        segments.update(
            {m: ([r[f"pred_{c}"] for c in COORDS], COLORS[m]) for m, r in rows.items()}
        )
        plot_segments(ax, images_dir / image, segments)
        kind = "false alarm" if notes[image].startswith("false") else "failure"
        errors = " | ".join(f"{m} {signed_error(r):+.0f}%" for m, r in rows.items())
        ax.set_title(f"{image.split('.')[0]} ({kind})\n{errors}", fontsize=9)


def unannotated_counts(unl):
    import pandas as pd

    counts = pd.DataFrame({m: level_counts(u) for m, u in unl.items()}).T
    counts["flagged"] = counts[["scale_error", "high", "review"]].sum(axis=1)
    counts["images"] = [len(u) for u in unl.values()]
    counts["C alone"] = [int((u.checks_fired == "C").sum()) for u in unl.values()]
    counts["no_scale"] = [
        int((u.scale_status == "no_scale").sum()) for u in unl.values()
    ]
    return counts


def top_high_grid(axes, unl_model, images_dir, n=12):
    """The n highest-ranked 'high' images of one ensemble (fold points + median)."""
    import pandas as pd

    from scripts import flag_outliers as fo
    from scripts import show_landmarks as sl

    df, folder = sl.load(unl_model)
    flags = pd.read_csv(folder / "outliers.csv")
    high = flags[flags.flag_level == "high"]
    top = fo.rank_flagged(high).image.map(sl.stem)[:n]
    df = df.merge(flags[["image", "flag_level"]], on="image").set_index(
        "stem", drop=False
    )
    for ax, (_, row) in zip(axes, df.loc[top].iterrows()):
        sl.draw(ax, row, images_dir)
        ax.title.set_fontsize(8)
    for ax in list(axes)[len(top) :]:
        ax.axis("off")
    return high


def scale_error_table(analysis):
    """scale_errors.csv of both unannotated ensembles, with correction and cause."""
    import pandas as pd

    df = pd.concat(
        {
            m: pd.read_csv(analysis / u / "scale_errors.csv")
            for m, (_, u) in RUNS.items()
        },
        names=["model"],
    ).reset_index(level=0)
    df["correction"] = df["implied_px_per_mm"] / df["px_per_mm"]
    um = df["legend_raw"].str.contains(r"[uµ]m", case=False, regex=True, na=False)
    df["cause"] = np.where(um, "um-unit bug", "misread label")
    cols = [
        "model",
        "image",
        "species",
        "legend_raw",
        "scale_mm",
        "px_per_mm",
        "implied_px_per_mm",
        "correction",
        "wl_ratio_ref",
        "cause",
    ]
    return df[cols].sort_values(["image", "model"]).reset_index(drop=True)


def key_numbers(oof, unl, val, test_dir):
    """The numbers quoted in the conclusion, one row per model (+ test part)."""
    import pandas as pd

    from scripts.flag_outliers import wl_metrics

    rows = {}
    for m in RUNS:
        a, u = oof[m], unl[m]
        mae, mape = wl_metrics(a)
        rows[m] = {
            "OOF WL MAE (mm)": round(mae, 4),
            "OOF WL MAPE (%)": round(mape, 2),
            "OOF endpoint error (px)": round(val[m].landmark_err_px.mean(), 1),
            "OOF images > 20% error": int((a.ape_pct > 20).sum()),
            "... of them flagged": int(((a.ape_pct > 20) & a.flag_any).sum()),
            "OOF flagged": int(a.flag_any.sum()),
            "OOF flagged with error < 5%": int((a.flag_any & (a.ape_pct < 5)).sum()),
            "unannotated flagged": int(u.flag_any.sum()),
            "unannotated C alone (%)": round((u.checks_fired == "C").mean() * 100, 1),
            "unannotated scale_error": int((u.flag_level == "scale_error").sum()),
        }
    table = pd.DataFrame({m: pd.Series(d, dtype=object) for m, d in rows.items()})
    test = None
    if (test_dir / "paired.csv").exists():
        s = pd.read_csv(test_dir / "summary.csv", index_col="run")
        p = pd.read_csv(test_dir / "paired.csv", index_col="metric")
        test = pd.DataFrame(
            {
                "ResNet-34": s.loc[
                    "landmarks_resnet34_s1", ["WL_MAE_mm", "landmark_err_px"]
                ],
                "Heatmap": s.loc[
                    "landmarks_heatmap_s1", ["WL_MAE_mm", "landmark_err_px"]
                ],
                "Heatmap − ResNet-34": p.loc[
                    ["WL_MAE_mm", "landmark_err_px"], "mean_diff_b_minus_a"
                ],
                "95% CI low": p.loc[["WL_MAE_mm", "landmark_err_px"], "ci95_low"],
                "95% CI high": p.loc[["WL_MAE_mm", "landmark_err_px"], "ci95_high"],
            }
        )
        test.attrs["n"] = int(s["n"].iloc[0])
    return table, test
