"""Draw true (green) and predicted (red) Weber's length landmarks on images.

Reads a predictions CSV in the val_errors.csv format (coordinates already in
image pixels, origin top-left). Rows without ground truth (empty true_*) show
the prediction only; per-fold points (fold<k>_x1..y2, e.g. from
predict_unlabeled.py) are drawn as small dots. Titles show the species and
mor_dig WL; if an outliers.csv sits next to it, flags are added as well.

Examples:
    python scripts/show_landmarks.py --model cv_resnet34_oof --images antweb1038566_p_1
    python scripts/show_landmarks.py --model cv_resnet34_oof --flagged
    python scripts/show_landmarks.py --model cv_resnet34_oof --worst 10
    python scripts/show_landmarks.py --model unlabeled_cv_ensemble --most-flagged 12 --grid
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def stem(name):
    return re.sub(r"\.jpe?g$", "", str(name), flags=re.IGNORECASE)


def load(model, mor_dig_path=ROOT / "data" / "mor_dig.csv"):
    folder = ROOT / "outputs" / "analysis" / model
    df = pd.read_csv(folder / "val_errors.csv")
    df["stem"] = df.image.map(stem)
    if Path(mor_dig_path).exists():
        m = pd.read_csv(mor_dig_path)
        m = m.assign(stem=m.image.map(stem)).rename(columns={"WL": "mor_dig_wl_mm"})
        df = df.merge(m[["stem", "species", "mor_dig_wl_mm"]], on="stem", how="left")
    out = folder / "outliers.csv"
    if out.exists():
        o = pd.read_csv(out)
        o["stem"] = o.image.map(stem)
        keep = [
            "stem",
            "flag_any",
            "checks_fired",
            "n_checks",
            "rel_err_ref",
            "z_fold_spread",
        ]
        df = df.merge(o[[c for c in keep if c in o]], on="stem", how="left")
    return df, folder


def has_truth(row):
    return all(pd.notna(row.get(f"true_{c}")) for c in ("x1", "y1", "x2", "y2"))


def fold_names(row):
    """fold0, fold1, ... for which the row has fold point columns."""
    return sorted(
        {k[: k.index("_")] for k in row.index if re.match(r"fold\d+_x1$", k)},
        key=lambda f: int(f[4:]),
    )


def fmt_mm(value):
    return f"{value:.2f} mm" if pd.notna(value) else "n/a"


def title_of(row):
    title = f"{row.stem}"
    if isinstance(row.get("species"), str):
        title += f" - {row.species}"
    parts = [f"WL mor_dig {fmt_mm(row.get('mor_dig_wl_mm'))}"]
    if has_truth(row):
        parts.append(f"true {fmt_mm(row.true_wl_mm)}")
    if pd.notna(row.get("pred_wl_mm")):
        parts.append(f"pred {fmt_mm(row.pred_wl_mm)}")
    else:
        parts.append("pred n/a (no scale)")
    if pd.notna(row.get("ape_pct")):
        parts.append(f"err {row.ape_pct:.1f}%")
    title += "\n" + " | ".join(parts)
    if isinstance(row.get("checks_fired"), str) and row.checks_fired not in ("", "-"):
        title += f" | flags: {row.checks_fired}"
    return title


def draw(ax, row, images_dir):
    img = Image.open(images_dir / f"{row.stem}.jpg").convert("RGB")
    ax.imshow(img)
    for k, fold in enumerate(fold_names(row)):
        ax.scatter(
            [row[f"{fold}_x1"], row[f"{fold}_x2"]],
            [row[f"{fold}_y1"], row[f"{fold}_y2"]],
            s=10,
            color="yellow",
            edgecolors="black",
            linewidths=0.4,
            zorder=4,
            label="folds" if k == 0 else None,
        )
    layers = [("pred", "red", "pred")]
    if has_truth(row):
        layers.insert(0, ("true", "lime", "true"))
    for prefix, color, label in layers:
        x = [row[f"{prefix}_x1"], row[f"{prefix}_x2"]]
        y = [row[f"{prefix}_y1"], row[f"{prefix}_y2"]]
        ax.plot(x, y, "-", color=color, lw=2, label=label)
        ax.scatter(x, y, s=60, color=color, edgecolors="black", zorder=3)
        ax.annotate(
            "1",
            (x[0], y[0]),
            color=color,
            xytext=(6, -6),
            textcoords="offset points",
            weight="bold",
        )
        ax.annotate(
            "2",
            (x[1], y[1]),
            color=color,
            xytext=(6, -6),
            textcoords="offset points",
            weight="bold",
        )
    ax.set_title(title_of(row), fontsize=9)
    ax.axis("off")
    ax.legend(loc="lower left", fontsize=8)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", default="cv_resnet34_oof")
    sel = p.add_mutually_exclusive_group(required=True)
    sel.add_argument("--images", nargs="+", help="image names (with or without .jpg)")
    sel.add_argument("--flagged", action="store_true", help="all images with flag_any")
    sel.add_argument("--worst", type=int, help="N images with the largest WL error")
    sel.add_argument(
        "--most-flagged",
        type=int,
        help="N flagged images with the most checks fired (needs outliers.csv)",
    )
    p.add_argument("--images-dir", default=str(ROOT / "data" / "images" / "original"))
    p.add_argument("--out", help="output folder (default: <model>/landmark_plots)")
    p.add_argument(
        "--grid", action="store_true", help="one grid PNG instead of one per image"
    )
    args = p.parse_args()

    df, folder = load(args.model)
    if args.images:
        wanted = {stem(i) for i in args.images}
        rows = df[df.stem.isin(wanted)]
        missing = wanted - set(rows.stem)
        if missing:
            print("Not in predictions:", ", ".join(sorted(missing)))
    elif args.flagged:
        if "flag_any" not in df:
            raise SystemExit(
                "No outliers.csv for this model: run flag_outliers.py first."
            )
        rows = df[df.flag_any.fillna(False).astype(bool)]
    elif args.most_flagged:
        if "n_checks" not in df:
            raise SystemExit("No n_checks in outliers.csv: run flag_outliers.py first.")
        # same order as flag_outliers.rank_flagged / outliers_examples.png
        keys = [
            c
            for c in ["n_checks", "abs_wl_err_mm", "rel_err_ref", "z_fold_spread"]
            if c in df
        ]
        rows = (
            df[df.n_checks.fillna(0) > 0]
            .sort_values(keys, ascending=False, na_position="last")
            .head(args.most_flagged)
        )
    else:
        rows = df.nlargest(args.worst, "ape_pct")
    if rows.empty:
        raise SystemExit("Nothing to plot.")

    out = Path(args.out) if args.out else folder / "landmark_plots"
    out.mkdir(parents=True, exist_ok=True)
    images_dir = Path(args.images_dir)

    if args.grid:
        n = len(rows)
        cols = min(3, n)
        nrows = -(-n // cols)
        fig, axes = plt.subplots(
            nrows, cols, figsize=(6 * cols, 3.2 * nrows), squeeze=False
        )
        for ax, (_, row) in zip(axes.flat, rows.iterrows()):
            draw(ax, row, images_dir)
        for ax in list(axes.flat)[n:]:
            ax.axis("off")
        fig.tight_layout()
        path = out / "grid.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        print("Saved", path)
    else:
        for _, row in rows.iterrows():
            fig, ax = plt.subplots(figsize=(10, 5))
            draw(ax, row, images_dir)
            fig.tight_layout()
            path = out / f"{row.stem}.png"
            fig.savefig(path, dpi=120)
            plt.close(fig)
            print("Saved", path)


if __name__ == "__main__":
    main()
