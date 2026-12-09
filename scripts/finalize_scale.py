"""Recompute data/scale_auto.csv from its cached OCR text, without rerunning OCR.

Notebook 02 detects the bar and reads the legend once (slow). This script repeats only its
last step (parse the legend, accept values seen in the original 500 manual annotations of the same
source, as Notebook 02 did),
so a fix to parse_mm reaches the export:

    python scripts/finalize_scale.py
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT_PATH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_PATH))

from src.utils.scale_detection import finalize  # noqa: E402

COLUMNS = ["image", "len_px", "legend_raw", "scale_mm", "check", "px_per_mm", "source"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scales", default="data/scale_auto.csv")
    parser.add_argument("--annotations", default="data/WL_digitalized_new.csv")
    args = parser.parse_args(argv)

    path = ROOT_PATH / args.scales
    old = pd.read_csv(path)
    annotations = pd.read_csv(ROOT_PATH / args.annotations)
    annotations = annotations[
        annotations.original_500
    ]  # the legend values Notebook 02 accepted
    new = finalize(old[["image", "len_px", "legend_raw"]], annotations)
    newline = (
        "\r\n" if b"\r\n" in path.read_bytes()[:4096] else "\n"
    )  # keep the file's line endings
    new[COLUMNS].to_csv(path, index=False, lineterminator=newline)

    changed = old.set_index("image")[["scale_mm", "check"]].compare(
        new.set_index("image")[["scale_mm", "check"]]
    )
    print(
        f"{len(changed)} of {len(new)} rows changed; {int((~new.check).sum())} scales accepted. Saved {path}"
    )


if __name__ == "__main__":
    main()
