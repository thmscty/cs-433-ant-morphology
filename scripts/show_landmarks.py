"""Draw true (green) and predicted (red) Weber's length landmarks on images.

Reads a predictions CSV in the val_errors.csv format (coordinates already in
image pixels, origin top-left). If an outliers.csv sits next to it, species
and flags are added to the titles.

Examples:
    python scripts/show_landmarks.py --model cv_resnet34_oof --images antweb1038566_p_1
    python scripts/show_landmarks.py --model cv_resnet34_oof --flagged
    python scripts/show_landmarks.py --model cv_resnet34_oof --worst 10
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


def load(model):
    folder = ROOT / "outputs" / "analysis" / model
    df = pd.read_csv(folder / "val_errors.csv")
    df["stem"] = df.image.map(stem)
    out = folder / "outliers.csv"
    if out.exists():
        o = pd.read_csv(out)
        o["stem"] = o.image.map(stem)
        keep = [c for c in ["stem", "species", "flag_any", "checks_fired"] if c in o]
        df = df.merge(o[keep], on="stem", how="left")
    return df, folder


def draw(ax, row, images_dir):
    img = Image.open(images_dir / f"{row.stem}.jpg").convert("RGB")
    ax.imshow(img)
    for prefix, color, label in [("true", "lime", "true"), ("pred", "red", "pred")]:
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
    title = f"{row.stem}"
    if isinstance(row.get("species"), str):
        title += f" - {row.species}"
    title += (
        f"\nWL true {row.true_wl_mm:.2f} mm | pred {row.pred_wl_mm:.2f} mm"
        f" | err {row.ape_pct:.1f}%"
    )
    if isinstance(row.get("checks_fired"), str) and row.checks_fired:
        title += f" | flags: {row.checks_fired}"
    ax.set_title(title, fontsize=9)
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
