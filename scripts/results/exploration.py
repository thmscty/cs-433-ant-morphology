"""Data checks and report figures for notebook 01."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from scripts.results import analysis, plots
from src.datasets.ant_landmarks import load_annotations
from src.utils.io_utils import ROOT_PATH

OUT = ROOT_PATH / "outputs/eda"


def export(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.show()


def sampling(names, wl):
    """Use the entire filename for matching, and the first letters for counts."""
    names = pd.Index(sorted(names), name="image")
    first = pd.Index(wl.loc[wl.original_500, "image"])
    added = pd.Index(wl.loc[~wl.original_500, "image"])
    assert names.is_unique and wl.image.is_unique and wl.image.isin(names).all()
    assert len(first) == 500 and names[: len(first)].equals(first.sort_values())
    groups = {
        "Collection": names,
        "Original": first,
        "Additional": added,
        "Expanded": first.append(added),
    }
    counts = (
        pd.DataFrame(
            {
                k: g.str.extract(r"^([a-z]+)", expand=False).value_counts()
                for k, g in groups.items()
            }
        )
        .fillna(0)
        .astype(int)
        .rename_axis("Prefix")
    )
    # Keep filenames that do not start with a letter in the denominator.
    totals = pd.Series({k: len(g) for k, g in groups.items()})
    if (totals != counts.sum()).any():
        counts.loc["No letter prefix"] = totals - counts.sum()
    counts.sort_values("Collection", ascending=False).to_csv(OUT / "prefix_counts.csv")
    return pd.DataFrame(
        {
            "Photos": totals,
            "CASENT": counts.loc["casent"],
            "CASENT (%)": 100 * counts.loc["casent"] / totals,
        }
    )


def distance(df, target):
    return np.hypot(
        df[f"X2_{target}"] - df[f"X1_{target}"], df[f"Y2_{target}"] - df[f"Y1_{target}"]
    )


def original_release(wl):
    """Check the earlier clicks against the expanded release where available."""
    path = analysis.DATA / "WL_digitalized.csv"
    if not path.exists():
        path = OUT / "inputs/WL_digitalized.csv"
    if not path.exists():
        return None
    old = pd.read_csv(path, index_col="image")
    new = wl[wl.original_500].set_index("image")
    assert old.index.is_unique and old.index.equals(new.index.sort_values())
    new = new.loc[old.index, old.columns]
    np.testing.assert_allclose(new.scale, old.scale)
    usable, dropped = load_annotations(path, analysis.PHOTOS)
    audit = pd.DataFrame(
        {
            "Original WL (px)": distance(old, "WL"),
            "Revised WL (px)": distance(new, "WL"),
            "Revised": (new - old).abs().max(axis=1).gt(0.001),
            "Originally usable": old.index.isin([r["image_name"] for r in usable]),
        }
    )
    assert dropped == (~audit["Originally usable"]).sum()
    assert audit["Originally usable"].equals(audit["Original WL (px)"].ge(50))
    assert audit.loc[~audit["Originally usable"], "Revised"].all()
    audit.to_csv(OUT / "annotation_history.csv")
    return old


def repeats(wl, original):
    """Reconstruct both lengths with each observer's own bar and common legend."""
    rows = pd.read_csv(
        analysis.DATA / "WL_comparison_errors_150.csv", index_col="image"
    )
    assert (
        rows.index.is_unique and rows.index.isin(wl.loc[wl.original_500, "image"]).all()
    )
    result = pd.DataFrame(index=rows.index)
    for code, label in [("ref", "Lab"), ("stud", "Team")]:
        clicks = rows.rename(columns=lambda s: s.removesuffix("_" + code))
        if code == "ref" and original is not None:
            np.testing.assert_allclose(
                clicks[original.columns], original.loc[rows.index], atol=1e-6
            )
        length = distance(clicks, "WL") * rows.scale / distance(clicks, "scale")
        np.testing.assert_allclose(length, rows[f"WL_real_{code}"])
        result[label] = length
    result["Difference (mm)"] = result.Team - result.Lab
    result["Absolute (mm)"] = result["Difference (mm)"].abs()
    result["Absolute (%)"] = 100 * result["Absolute (mm)"] / result.Lab
    np.testing.assert_allclose(result["Absolute (mm)"], rows.WL_real_abs_err)
    np.testing.assert_allclose(result["Absolute (%)"], rows.WL_real_rel_err_pct)
    return result


def annotation_example(name, wl, measurements):
    row = measurements.loc[name]
    label = wl.set_index("image").loc[name]
    fig, ax = plt.subplots(figsize=(7.5, 4.3), layout="constrained")
    with Image.open(analysis.PHOTOS / name) as photo:
        ax.imshow(photo)
        bar = [
            label.X1_scale,
            photo.height - label.Y1_scale,
            label.X2_scale,
            photo.height - label.Y2_scale,
        ]
    plots.show_segment(
        ax, row.landmarks_px, "o-", f"WL {row.wl_mm:.3f} mm", color="cyan"
    )
    plots.show_segment(
        ax, bar, "o-", f"Scale bar {label.scale:g} mm", color="darkorange"
    )
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title(name, fontsize=10)
    ax.axis("off")
    export(fig, "manual_landmarks")
