"""Figures for notebook 06. All comparisons use the same colors and original pixel coordinates."""

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from scripts import flag_new_images as qc
from scripts import plot_flags
from scripts.evaluate_test import bootstrap_ci
from scripts.results.analysis import DATA, MODELS, PHOTOS, XY
from scripts.results.review import LEVELS

COLORS = {
    "mean": "#777777",
    "linear": "#165e8e",
    "wl005": "#368596",
    "augmented": "#6698c4",
    "efficientnet": "#387244",
    "efficientnet_augmented": "#86a644",
    "heatmap": "#8a3851",
    "heatmap_augmented": "#c25163",
    "ebnet_full": "#713f98",
    "ebnet": "#b388cf",
}
EBNET = ("ebnet_full", "ebnet")
PERCENTILES = (0.1, 0.5, 0.9)
REPORT_RC = {
    "pdf.fonttype": 42,  # embed real fonts: text stays vector and sharp
    "ps.fonttype": 42,
    "font.size": 8,
    "savefig.dpi": 300,
}
REPORT_LABELS = {
    "mean": "Mean landmarks (M)",
    "linear": "ResNet-34 linear (L)",
    "wl005": "Linear + WL loss",
    "augmented": "MLP + geo",
    "heatmap": "Heatmap (H)",
    "heatmap_augmented": "Heatmap + geo",
    "efficientnet": "EffNet-B0 linear (EN)",
    "efficientnet_augmented": "EffNet-B0 MLP + geo",
    "ebnet_full": "EB-Net 192×256",
    "ebnet": "EB-Net 96×128",
}


def show_segment(ax, xy, style, label=None, **kwargs):
    x, y = np.asarray(xy).reshape(2, 2).T
    ax.plot(x, y, style, lw=2, ms=5, label=label, **kwargs)


def show_photo(ax, row):
    with Image.open(row.path) as photo:
        ax.imshow(photo)
    show_segment(ax, row.landmarks_px, "o-c", "Manual")
    ax.axis("off")


def percentile_indices(values):
    order = np.argsort(np.asarray(values))
    for q in PERCENTILES:
        yield q, order[round(q * (len(order) - 1))]


def dataset(parts, train, morph):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), constrained_layout=True)
    counts = [
        len(list(PHOTOS.glob("*.jpg"))),
        sum(map(len, parts.values())),
        *map(len, parts.values()),
    ]
    bars = axes[0].barh(
        ["All photos", "Digitized", "Train", "Validation", "Test"],
        counts,
        color=["#84999d", "#527d80", "#22566e", "#b37832", "#784369"],
    )
    axes[0].invert_yaxis()
    axes[0].bar_label(bars, padding=3)
    axes[0].set(xlabel="Images", xlim=(0, counts[0] * 1.28), title="Expanded dataset")

    for ax, (_, i) in zip(axes[1:], percentile_indices(train.wl_mm)):
        row = train.iloc[i]
        show_photo(ax, row)
        species = morph.at[Path(row.name).stem, "species"]
        ax.set_title(f"{species}\nManual WL {row.wl_mm:.2f} mm")
    axes[1].legend(loc="lower left", fontsize=8)
    plt.show()


def baseline(truth, points, errors):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
    for ax, (q, i) in zip(axes, percentile_indices(errors)):
        show_photo(ax, truth.iloc[i])
        show_segment(ax, points[i], "x--", "Mean baseline")
        ax.set_title(f"{q:.0%} error percentile · {errors.iloc[i]:.3f} mm")
    axes[0].legend(fontsize=8)
    plt.show()


def model_bars(table, keys, *, parameters=False):
    subset = table.loc[keys]
    columns = [("Validation WL MAE (mm)", subset["MAE (mm)"], "%.4f")]
    if parameters:
        columns.append(("Model parameters (millions)", subset.Parameters / 1e6, "%.2f"))
    fig, axes = plt.subplots(
        1,
        len(columns),
        figsize=(11, 3.2) if parameters else (8, 2.9),
        sharey=True,
        squeeze=False,
        constrained_layout=True,
    )
    for ax, (label, values, fmt) in zip(axes[0], columns):
        bars = ax.barh(subset.Model, values, color=[COLORS[k] for k in keys])
        ax.bar_label(bars, fmt=fmt, padding=3)
        ax.set(xlabel=label, xlim=(0, values.max() * 1.22))
    axes[0, 0].invert_yaxis()
    plt.show()


def _learning_curves(mae_ax, loss_ax, key, history):
    style = dict(color=COLORS[key], label=MODELS[key], lw=1.3)
    mae = history.val_WL_MAE_mm
    mae_ax.plot(history.index, mae, **style)
    mae_ax.scatter(mae.idxmin(), mae.min(), color=COLORS[key], s=20, zorder=3)
    if loss_ax is not None:
        loss_ax.plot(history.index, history.val_loss, **style)
        loss_ax.plot(history.index, history.loss, "--", lw=1, color=COLORS[key])


def ebnet_curves(histories):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), constrained_layout=True)
    for key in EBNET:
        _learning_curves(axes[0], axes[1], key, histories[key])
    axes[0].set(
        title="Checkpoint selection",
        xlabel="Epoch",
        ylabel="Batch-averaged validation WL MAE (mm)",
    )
    axes[1].set(
        title="Validation (solid) and training window (dashed)",
        xlabel="Epoch",
        ylabel="Coordinate MSE",
        yscale="log",
    )
    axes[0].legend(fontsize=8)
    plt.show()


def training(histories, table):
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), constrained_layout=True)
    for key, history in histories.items():
        loss_ax = axes[2] if "heatmap" in key else axes[1]
        if key in EBNET:
            loss_ax = None  # Coordinate MSE has its own panel in section 4.
        _learning_curves(axes[0], loss_ax, key, history)
        x, y = table.at[key, "CPU ms/image"], table.at[key, "MAE (mm)"]
        axes[3].scatter(x, y, color=COLORS[key])
        if key in EBNET:
            axes[3].annotate(
                MODELS[key],
                (x, y),
                xytext=(6, -7),
                textcoords="offset points",
                color=COLORS[key],
                fontsize=8,
            )
    axes[3].set(xlabel="Recorded CPU ms/image", ylabel="Validation MAE (mm)")
    for ax, label in zip(
        axes,
        [
            "Validation MAE (mm)",
            "Smooth L1 (+ optional WL loss)",
            "Heatmap cross-entropy",
        ],
    ):
        ax.set(xlabel="Epoch", ylabel=label)
    axes[0].set_yscale("log")
    axes[1].legend(fontsize=6.5)
    axes[2].legend(fontsize=7)
    plt.show()


def _cumulative(ax, values, label, maximum=1, **kwargs):
    fraction = np.arange(1, len(values) + 1) / len(values)
    ax.step(np.sort(values), maximum * fraction, where="post", label=label, **kwargs)


def validation_errors(truth, residuals, order, winner):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4), constrained_layout=True)
    for key in order:
        pct = 100 * residuals[key].abs() / truth.wl_mm
        _cumulative(axes[0], pct, MODELS[key], maximum=100, color=COLORS[key])
    for key in ["ebnet_full", "linear", winner]:
        axes[1].scatter(
            truth.wl_mm,
            residuals[key],
            s=15,
            alpha=0.65,
            color=COLORS[key],
            label=MODELS[key],
        )
    axes[0].set(
        xlim=(0, 25),
        ylim=(0, 101),
        xlabel="Absolute WL error threshold (%)",
        ylabel="Images within threshold (%)",
    )
    axes[0].legend(fontsize=7, loc="lower right")
    axes[1].axhline(0, color="0.4", lw=0.8)
    axes[1].set(xlabel="Manual WL (mm)", ylabel="Predicted − manual WL (mm)")
    axes[1].legend(fontsize=8)
    plt.show()


def specimen_gallery(names, title, truth, exports, gallery_models):
    fig, axes = plt.subplots(
        len(names),
        len(gallery_models),
        figsize=(14, 2.5 * len(names)),
        squeeze=False,
        constrained_layout=True,
    )
    fig.suptitle(title + " · manual endpoints in cyan, predictions in orange")
    for name, panels in zip(names, axes):
        row = truth.loc[name]
        with Image.open(row.path) as photo:
            width, height = photo.size
            photo.thumbnail((600, 420))
            for ax, key in zip(panels, gallery_models):
                ax.imshow(photo, extent=(0, width, height, 0))
                show_segment(ax, row.landmarks_px, "o-c", "Manual")
                pred = exports[key].loc[name]
                show_segment(ax, pred[XY], "x--", color="darkorange")
                pct = 100 * abs(pred.pred_wl_mm - row.wl_mm) / row.wl_mm
                ax.set_title(
                    f"{MODELS[key]} · {pct:.1f}% WL error\n{Path(name).stem}",
                    fontsize=8,
                )
                ax.axis("off")
    plt.show()


def scale_errors(accepted):
    errors = accepted[["abs_err_mm", "abs_err_mm_auto"]].rename(
        columns={"abs_err_mm": "Manual scale", "abs_err_mm_auto": "Automatic scale"}
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), constrained_layout=True)
    for label, values in errors.items():
        _cumulative(axes[0], values, label)
    axes[0].set(
        xlabel="Absolute WL error (mm, linear below 0.1)",
        ylabel="Fraction of paired images",
    )
    axes[0].set_xscale("symlog", linthresh=0.1)
    axes[0].legend()
    worst = errors.nlargest(4, "Automatic scale")
    worst.rename(index=lambda name: Path(name).stem).plot.barh(ax=axes[1])
    axes[1].set(
        xlabel="Absolute WL error (mm)",
        title="Four largest automatic-scale errors",
        ylabel="",
    )
    plt.show()


def trigger(row):
    why = []
    if row.flag_A_wl_range or row.flag_level == "scale_error":
        why.append(f"WL {row.wl_ratio_ref:.1f}× {row.check_A_level} median")
    if row.flag_B_wl_body:
        why.append(f"WL/body z {row.z_wl_body:+.1f}")
    if row.missing_scale:
        why.append("no accepted scale")
    if row.qc_unavailable:
        why.append("incomplete QC")
    if row.flag_C_confidence:
        why.append(f"weak peak z {row.z_confidence:+.1f}")
    if row.flag_C_flip:
        why.append(f"flip shift z {row.z_flip:+.1f}")
    return ", ".join(why) or "Passed"


def flag_examples(flagged):
    examples = (
        flagged.reset_index()
        .sort_values(["n_checks", "image"], ascending=[False, True])
        .drop_duplicates("flag_level")
        .set_index("flag_level", drop=False)
    )
    levels = [level for level in LEVELS if level in examples.index]
    fig, axes = plt.subplots(
        1,
        len(levels),
        figsize=(4 * len(levels), 3.5),
        squeeze=False,
        constrained_layout=True,
    )
    for ax, level in zip(axes[0], levels):
        ax.axis("off")
        r = examples.loc[level]
        with Image.open(PHOTOS / r.image) as im:
            im.thumbnail((600, 400))
            ax.imshow(im, extent=(0, r.width, r.height, 0))
        show_segment(ax, r[XY], "x-", color="darkorange")
        ax.set_title(f"{level} · {r.cohort}\n{Path(r.image).stem}", fontsize=9)
        ax.text(
            0.5,
            -0.02,
            trigger(r),
            transform=ax.transAxes,
            ha="center",
            va="top",
            wrap=True,
            fontsize=8,
        )
    plt.show()


def heatmaps(photos, red, maps):
    fig, axes = plt.subplots(
        len(photos),
        3,
        figsize=(10, 2.25 * len(photos)),
        squeeze=False,
        constrained_layout=True,
    )
    for (name, image), panels, channel, peaks in zip(photos.items(), axes, red, maps):
        panels[0].imshow(image)
        panels[1].imshow(channel, cmap="coolwarm")
        panels[2].imshow(peaks, cmap="magma")
        for ax, title in zip(
            panels, [name, "Normalized red channel", "Endpoint peak probabilities"]
        ):
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    plt.show()


def decisions(photos, demo_scales, decisions, manual, output=None):
    """The export retains bar length but no box. Locate the crop with the manual clicks."""
    fig, axes = plt.subplots(
        len(photos),
        2,
        squeeze=False,
        figsize=(10, 2.65 * len(photos)),
        constrained_layout=True,
        width_ratios=[1, 1.25],
    )
    for (zoom, scene), (name, im) in zip(axes, photos.items()):
        r, label, scale = decisions.loc[name], manual.loc[name], demo_scales.loc[name]
        x = np.array([label.X1_scale, label.X2_scale])
        y = im.height - np.array([label.Y1_scale, label.Y2_scale])
        pad = max(65, np.ptp(x) * 0.4)
        zoom.imshow(im)
        zoom.plot(x, y, "o-", color="#007989", lw=2, ms=3)
        zoom.set_xlim(max(0, x.min() - pad), min(im.width, x.max() + pad))
        zoom.set_ylim(min(im.height, y.max() + pad), max(0, y.min() - pad))
        zoom.set_title(
            f"Stored span {scale.len_px:g} px · OCR {scale.legend_raw!r}\n"
            f"Manual {np.hypot(np.ptp(x), np.ptp(y)):.1f} px · {label.scale:g} mm",
            fontsize=9,
        )
        scene.imshow(im)
        show_segment(scene, r[XY], "x-", color="darkorange")
        value = "unavailable" if r.missing_scale else f"{r.pred_wl_mm:.3f} mm"
        scene.set_title(f"{name} · {value}\n{trigger(r)}", fontsize=9)
        zoom.axis("off")
        scene.axis("off")
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(output.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    plt.show()


def gallery(photos, peaks, decisions, demo_scales, labels, test_truth, out_dir):
    """Report figure 3: the four test examples, 3 rows x 4 columns.

    Saves ``fig_gallery.pdf`` (vector text) and ``fig_gallery.png`` (300 dpi) to out_dir.
    """
    out_dir = Path(out_dir)
    with plt.rc_context(REPORT_RC):
        manual = labels.set_index("image")
        letters = "abcd"
        fig, axes = plt.subplots(
            3,
            4,
            figsize=(7.16, 4.8),
            dpi=200,
            constrained_layout=True,
            gridspec_kw={"height_ratios": [1, 1, 0.55]},
        )
        for k, (name, im) in enumerate(photos.items()):
            W, H = im.size
            r, lab, sc = decisions.loc[name], manual.loc[name], demo_scales.loc[name]
            gt = np.asarray(test_truth.loc[name, "landmarks_px"], dtype=float).reshape(
                2, 2
            )
            pr = r[XY].to_numpy(dtype=float).reshape(2, 2)

            # Row 1: photo with manual (teal) and predicted (orange) endpoints
            ax = axes[0, k]
            ax.imshow(im)
            ax.plot(*gt.T, "o-", color="#007989", lw=1.5, ms=3, label="Manual")
            ax.plot(*pr.T, "x-", color="darkorange", lw=1.5, ms=4, label="Predicted")
            value = (
                "no scale"
                if r.missing_scale
                else f"{r.pred_wl_mm:.3f} mm (manual {test_truth.loc[name, 'wl_mm']:.3f})"
            )
            ax.set_title(
                f"({letters[k]}) {name.replace('_p_1.jpg', '')}\n{value}\n{trigger(r)}",
                fontsize=8,
            )

            # Row 2: predicted heatmap (max over the two endpoints) over the photo
            ax = axes[1, k]
            ax.imshow(im.convert("L"), cmap="gray")
            hm = np.asarray(
                peaks[k].detach() if hasattr(peaks[k], "detach") else peaks[k],
                dtype=float,
            )
            ax.imshow(hm / hm.max(), extent=(0, W, H, 0), cmap="magma", alpha=0.6)

            # Row 3: scale-bar crop around the manual clicks, with the stored reading
            ax = axes[2, k]
            x = np.array([lab.X1_scale, lab.X2_scale])
            y = H - np.array([lab.Y1_scale, lab.Y2_scale])
            pad = max(65, np.ptp(x) * 0.4)
            ax.imshow(im)
            ax.plot(x, y, "o-", color="#007989", lw=1.5, ms=2)
            ax.set_xlim(max(0, x.min() - pad), min(W, x.max() + pad))
            ax.set_ylim(min(H, y.max() + pad), max(0, y.min() - pad))
            ax.set_title(
                f"auto {sc.len_px:g} px, OCR {sc.legend_raw!r}\n"
                f"manual {np.hypot(np.ptp(x), np.ptp(y)):.0f} px, {lab.scale:g} mm",
                fontsize=8,
            )
        for ax in axes.flat:
            ax.axis("off")
        axes[0, 0].legend(loc="lower left", fontsize=7, frameon=False)
        fig.savefig(out_dir / "fig_gallery.pdf", bbox_inches="tight")  # for Overleaf
        fig.savefig(out_dir / "fig_gallery.png", dpi=300, bbox_inches="tight")
    plt.close(fig)  # the returned Figure is displayed once by the notebook
    return fig


def paired_errors(truth, residuals, pairs):
    """Percentage errors for each specimen against the same reference photograph."""
    pct = 100 * residuals.abs().div(truth.wl_mm, axis="index")
    fig, axes = plt.subplots(
        1, len(pairs), figsize=(12.5, 3.3), constrained_layout=True, squeeze=False
    )
    for ax, (reference, variant) in zip(axes[0], pairs):
        x, y = pct[reference], pct[variant]
        limit = 1.05 * max(x.max(), y.max())
        ax.plot([0, limit], [0, limit], "--", color="#777", lw=0.8)
        ax.scatter(x, y, color=COLORS[variant], alpha=0.68, s=14, lw=0)
        ax.set(
            aspect="equal",
            xlim=(0, limit),
            ylim=(0, limit),
            xlabel=f"{MODELS[reference]} error (%)",
        )
        ax.set_title(
            f"{MODELS[variant]}\n{(y < x).sum()} improved · {(y == x).sum()} tied",
            fontsize=9,
        )
        ax.tick_params(labelsize=8)
    axes[0, 0].set_ylabel("Variant error (%)")
    plt.show()


def length_agreement(truth, exports, keys, out_path=None):
    """Predicted against manual Weber's length, one panel per model.

    With out_path, draws the one-column report version (3.5 in wide, vector fonts)
    and saves it as PDF plus a 300-dpi PNG.
    """
    report = out_path is not None
    with plt.rc_context(REPORT_RC if report else {}):
        fig, axes = plt.subplots(
            1,
            len(keys),
            figsize=(3.5, 2.1) if report else (10.4, 3.3),
            constrained_layout=True,
            sharex=True,
            sharey=True,
        )
        limit = 1.05 * max(
            truth.wl_mm.max(), *(exports[k].pred_wl_mm.max() for k in keys)
        )
        for ax, key in zip(np.atleast_1d(axes), keys):
            pred = exports[key].loc[truth.index, "pred_wl_mm"]
            ax.plot([0, limit], [0, limit], "--", color="#777", lw=0.9)
            ax.scatter(truth.wl_mm, pred, color=COLORS[key], alpha=0.66, s=16, lw=0)
            ax.set(
                aspect="equal",
                xlabel="Manual length (mm)",
                xlim=(0, limit),
                ylim=(0, limit),
            )
            if report:
                ax.set_title(textwrap.fill(MODELS[key], 18), fontsize=8)
            else:
                ax.set_title(MODELS[key], fontsize=10)
        np.atleast_1d(axes)[0].set_ylabel("Predicted length (mm)")
        if report:
            out_path = Path(out_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
            fig.savefig(out_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.show()


def validation_mae(
    residuals, out_path=None, highlight=("heatmap", "heatmap_augmented")
):
    """Validation WL MAE per model with 95% percentile-bootstrap intervals (one column)."""
    keys = list(REPORT_LABELS)
    errors = residuals[keys].abs()
    mae = errors.mean()
    ci = np.array([bootstrap_ci(errors[k]) for k in keys])  # (low, high) per model
    xerr = np.abs(ci.T - mae.to_numpy())
    rc = {
        **REPORT_RC,
        "font.family": "serif",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(3.5, 2.6), constrained_layout=True)
        colors = ["#2563a6" if k in highlight else "#929ba6" for k in keys]
        y = np.arange(len(keys))
        ax.barh(y, mae, height=0.65, color=colors)
        ax.errorbar(
            mae, y, xerr=xerr, fmt="none", ecolor="black", elinewidth=0.8, capsize=2
        )
        for yi, high, value in zip(y, ci[:, 1], mae):
            ax.text(high + 0.003, yi, f"{value:.4f}", va="center", fontsize=7)
        ax.set_yticks(y, [REPORT_LABELS[k] for k in keys])
        ax.invert_yaxis()
        ax.set_xlim(0, 1.2 * ci[:, 1].max())
        ax.set_xlabel("Validation MAE of WL (mm)\nerror bars: 95% bootstrap CI")
        if out_path is not None:
            out_path = Path(out_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
            fig.savefig(out_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.show()


def review_signals(morph, example):
    """Catalogue context on the left and a scale-free check on one specimen on the right."""
    fig, (genera, body) = plt.subplots(1, 2, figsize=(10, 3.1), constrained_layout=True)
    plot_flags.wl_boxplot(genera, morph.WL, morph.species.map(qc.genus_of))
    genera.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
    genera.xaxis.set_minor_formatter(plt.NullFormatter())
    genera.set_xlabel("Catalogue WL (mm, log scale)")
    genera.set_title("Ten most represented genera", fontsize=10)
    with Image.open(
        DATA / "images/mask" / Path(example.name).with_suffix(".png")
    ) as image:
        mask = np.array(image) > 0
    box = plot_flags.oriented_box(mask)
    body.imshow(mask, cmap="Greys", vmin=0, vmax=1.5)
    body.plot(*box[[0, 1, 2, 3, 0]].T, color="#16869a", lw=1.5)
    show_segment(body, example[XY], "x-", color="darkorange")
    body.set_ylim(box[:, 1].max() + 60, box[:, 1].min() - 60)
    body.set_title(
        f"{example.genus} · {Path(example.name).stem}\n"
        f"{example.pred_wl_px:.1f} px / {example.body_px:.1f} px = {example.wl_body_ratio:.3f}",
        fontsize=10,
    )
    body.axis("off")
    plt.show()


def heatmap_grid(table, out_path=None):
    """Compare every pair of learning rate and target width on a common MAE scale."""
    values = table["MAE (mm)"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), constrained_layout=True)
    for ax, (decay, group) in zip(axes, table.groupby("Weight decay")):
        matrix = group.pivot(index="σ", columns="Learning rate", values="MAE (mm)")
        image = ax.imshow(
            matrix,
            cmap="viridis_r",
            vmin=values.min(),
            vmax=values.max(),
            aspect="auto",
        )
        ax.set_xticks(range(len(matrix.columns)), [f"{x:g}" for x in matrix.columns])
        ax.set_yticks(range(len(matrix)), [f"{x:g}" for x in matrix.index])
        ax.set_xlabel("Initial learning rate")
        ax.set_title(f"Weight decay {decay:.5f}", fontsize=10)
        for (y, x), error in np.ndenumerate(matrix.to_numpy()):
            best = error == values.min()
            ax.text(
                x,
                y,
                f"{error:.5f}",
                ha="center",
                va="center",
                color="white" if image.norm(error) > 0.5 else "#172430",
                weight="bold" if best else "normal",
            )
            if best:
                ax.add_patch(
                    plt.Rectangle(
                        (x - 0.47, y - 0.47),
                        0.94,
                        0.94,
                        fill=False,
                        edgecolor="#172430",
                        lw=2,
                    )
                )
    axes[0].set_ylabel("Target σ (grid cells)")
    fig.colorbar(image, ax=axes, label="Validation MAE (mm)", shrink=0.9)
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with plt.rc_context({"pdf.fonttype": 42}):
            fig.savefig(out_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
            fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.show()
