"""
Write scripts/demo_images.txt: the 40 mor_dig images of the notebook 09 demo.

The file is a CSV (image, species, px_per_mm). It is both the image list of
`flag_new_images.py build-references --exclude-list` and the metadata CSV of
`flag_new_images.py flag --csv`. px_per_mm is the automatic scale of
data/scale_auto.csv when the extractor accepted it, else empty (no scale).

Selection (seed 0):
- antweb1008607_p_1 (Aenictus), an annotated image;
- casent0102556_p_1 (Strumigenys), a known scale error: its legend "0. 2 mm"
  was read as 2 mm instead of 0.2 mm (scale_errors.csv of both unlabeled
  runs). Its genus has enough mor_dig rows for a genus-level WL reference,
  which a scale_error needs;
- 38 unannotated images (the CV models never trained on them), one per
  genus, from 38 genera drawn at random among genera with >= 5 mor_dig rows.

    python scripts/make_demo_list.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.flag_outliers import genus_of  # noqa: E402

FIXED = ["antweb1008607_p_1", "casent0102556_p_1"]


def select_demo(mor_dig, annotated_keys, on_disk, n_total=40, seed=0, fixed=FIXED):
    """mor_dig rows of the demo: `fixed` first, then one image per random genus."""
    md = mor_dig.assign(genus=mor_dig["species"].map(genus_of))
    chosen = md.set_index("image").loc[list(fixed)].reset_index()
    pool = md[
        ~md["image"].isin(annotated_keys)
        & md["image"].isin(on_disk)
        & ~md["genus"].isin(chosen["genus"])
    ]
    sizes = md["genus"].value_counts()
    genera = sorted(g for g in pool["genus"].unique() if sizes[g] >= 5)
    rng = np.random.default_rng(seed)
    picked = rng.choice(genera, n_total - len(chosen), replace=False)
    rows = [
        pool[pool["genus"] == g].sample(1, random_state=int(rng.integers(1 << 31)))
        for g in sorted(picked)
    ]
    return pd.concat([chosen, *rows], ignore_index=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--out", default="scripts/demo_images.txt")
    args = p.parse_args(argv)

    mor_dig = pd.read_csv(ROOT / "data" / "mor_dig.csv")
    annotated = pd.read_csv(ROOT / "data" / "WL_digitalized.csv")["image"]
    annotated_keys = set(annotated.str.replace(r"\.jpe?g$", "", regex=True))
    on_disk = {p.stem for p in (ROOT / "data" / "images" / "original").glob("*.jpg")}
    demo = select_demo(mor_dig, annotated_keys, on_disk, args.n, args.seed)

    scales = pd.read_csv(ROOT / "data" / "scale_auto.csv")
    scales["image"] = scales["image"].str.replace(r"\.jpe?g$", "", regex=True)
    ok = scales["check"].eq(False) & (scales["px_per_mm"] > 0)
    scales["px_per_mm"] = scales["px_per_mm"].where(ok)
    demo = demo.merge(scales[["image", "px_per_mm"]], on="image", how="left")
    demo["image"] = demo["image"] + ".jpg"
    out = ROOT / args.out
    demo[["image", "species", "px_per_mm"]].to_csv(out, index=False)
    print(
        f"{len(demo)} images, {demo['species'].map(genus_of).nunique()} genera, "
        f"{demo['px_per_mm'].notna().sum()} with a scale -> {out.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
