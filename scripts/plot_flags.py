"""
Plotting and table helpers for notebooks/09_flag_new_images.ipynb (images not
in mor_dig.csv). Images are downscaled to at most 800 px.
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


def check_row(
    name,
    quantity,
    value,
    table,
    genus=None,
    *,
    min_n,
    floor,
    log=False,
    saved_z=None,
    fired=None,
):
    """
    One check as a table row: `value` against the reference row the script
    uses (genus if it has >= min_n rows, else global). With `log`, the z is
    computed on log(value) and the median is shown back in linear units.
    The z is asserted equal to `saved_z` (the value in flags.csv).
    """
    import pandas as pd

    from scripts.flag_new_images import lookup, z_from_stats

    med, mad, level, n = lookup(table, quantity, genus, min_n)
    z = z_from_stats(np.log(value) if log else value, med, mad, floor)
    assert saved_z is None or np.isclose(z, saved_z, equal_nan=True), name
    return pd.DataFrame(
        {
            "value": value,
            "reference": f"{level} (n = {n})",
            "median": np.exp(med) if log else med,
            "MAD": mad,
            "z": z,
            "fired": "yes" if fired else "no",
        },
        index=[name],
    )


def genus_reference_table(refs):
    """One row per genus: mor_dig WL and annotated WL / body and angle references."""
    import pandas as pd

    wide = refs[refs["level"] == "genus"].pivot(
        index="genus", columns="quantity", values=["n", "median", "mad"]
    )
    return pd.DataFrame(
        {
            "n (mor_dig)": wide[("n", "log_wl_mm")].astype("Int64"),
            "median WL (mm)": np.exp(wide[("median", "log_wl_mm")].astype(float)),
            "MAD (log WL)": wide[("mad", "log_wl_mm")].astype(float),
            "n (annotated)": wide[("n", "wl_body_mask")].astype("Int64"),
            "median WL / body": wide[("median", "wl_body_mask")].astype(float),
            "median angle (deg)": wide[("median", "angle_deg")].astype(float),
        }
    )
