"""Section 9 figures, also saved for the report."""

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from scripts.results import analysis, catalogue, plots


def export(fig, name):
    catalogue.OUT.mkdir(exist_ok=True, parents=True)
    for extension in ("png", "pdf"):
        fig.savefig(catalogue.OUT / f"{name}.{extension}", dpi=300, bbox_inches="tight")
    plt.show()


def parity(frame, manual=False):
    """Show every pair. The outer histogram bins collect the signed tails."""
    x = frame.catalogue_mm
    y = frame.manual_mm if manual else frame.pred_wl_mm
    label = "Manual" if manual else "Predicted"
    fig, (ax, hist) = plt.subplots(
        1, 2, figsize=(10, 4), layout="constrained", width_ratios=[1, 1.25]
    )
    end = 1.04 * max(x.max(), y.max())
    line = np.array([0, end])
    ax.fill_between(line, 0.9 * line, 1.1 * line, color="#dae9ef", label="±10%")
    ax.plot(line, line, "--", color="#333333", lw=1, label="Equal WL")
    groups = (
        [("Digitised", frame.index, "teal")]
        if manual
        else [
            ("Pass", frame.index[~frame.needs_review], "teal"),
            ("Review", frame.index[frame.needs_review], "darkorange"),
        ]
    )
    pct = 100 * (y / x - 1)
    values, colors, labels = [], [], []
    for name, idx, color in groups:
        ax.scatter(
            x.loc[idx],
            y.loc[idx],
            s=11,
            alpha=0.55,
            color=color,
            linewidths=0,
            rasterized=True,
            label=None if manual else name,
        )
        values.append(pct.loc[idx].clip(-21, 21))
        colors.append(color)
        labels.append(f"{name} (n = {len(idx):,})")
    ax.set(
        xlim=(0, end),
        ylim=(0, end),
        xlabel="Catalogue WL (mm)",
        ylabel=f"{label} WL (mm)",
        title=f"{label} versus catalogue · n = {len(x):,}",
    )
    ax.set_aspect("equal")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    hist.hist(
        values,
        bins=np.arange(-22, 23, 2),
        stacked=True,
        color=colors,
        label=labels,
        edgecolor="white",
        linewidth=0.5,
    )
    for t in [-10, 10]:
        hist.axvline(t, ls="--", color="#444444", lw=1)
    hist.set(
        xlabel=f"100 × ({label.lower()} − catalogue) / catalogue (%)",
        ylabel="Photographs",
        title="Signed relative difference",
    )
    hist.set_xticks([-21, -10, 0, 10, 21], ["<−20", "−10", "0", "10", "≥20"])
    hist.legend(frameon=False, fontsize=8)
    export(fig, "manual_agreement" if manual else "automatic_agreement")


def examples(rows, labels=None):
    """Use the original image coordinates for each segment and bar."""
    fig, axes = plt.subplots(1, len(rows), figsize=(12, 3.5), layout="constrained")
    for ax, (name, row) in zip(axes, rows.iterrows()):
        with Image.open(analysis.PHOTOS / name) as image:
            ax.imshow(image)
            if labels is not None:
                clicks = labels.loc[name]
                for key in ["WL", "scale"]:
                    segment = [
                        v
                        for i in (1, 2)
                        for v in (
                            clicks[f"X{i}_{key}"],
                            image.height - clicks[f"Y{i}_{key}"],
                        )
                    ]
                    plots.show_segment(ax, segment, "o-c")
                detail = f"Manual {row.manual_mm:.3f} mm"
            else:
                plots.show_segment(ax, row[analysis.XY], "x-", color="darkorange")
                state = "Review" if row.needs_review else "Pass"
                detail = f"Model {row.pred_wl_mm:.3f} mm · {state}"
        ax.set_title(
            f"{name}\nCatalogue {row.catalogue_mm:.2f} mm · {detail}", fontsize=10
        )
        ax.axis("off")
    export(fig, "manual_examples" if labels is not None else "automatic_examples")
