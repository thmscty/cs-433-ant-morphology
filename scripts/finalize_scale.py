"""Verify the YOLO catalogue export or finalize stored bar lengths and PaddleOCR text."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.datasets.ant_landmarks import (  # noqa: E402
    split_indices,
    validate_expanded_ids,
)
from src.utils.scale_yolo import COLUMNS, finalize, legend_rules  # noqa: E402


def training_rows(labels):
    """The expanded CSV contains all 804 usable rows, in split order before shuffling."""
    validate_expanded_ids(labels)
    wl = np.hypot(labels.X2_WL - labels.X1_WL, labels.Y2_WL - labels.Y1_WL)
    bar = np.hypot(labels.X2_scale - labels.X1_scale, labels.Y2_scale - labels.Y1_scale)
    if not (wl.ge(50) & bar.gt(0) & labels.scale.gt(0)).all():
        raise ValueError("Expected the complete expanded annotation file")
    order, bounds = split_indices(len(labels))
    return labels.iloc[order[slice(*bounds["train"])]]


def verify_export(table, labels, catalogue):
    """Check every cached decision by filename, without detecting bars or running OCR."""
    if set(table.image) != set(catalogue.image + ".jpg"):
        raise ValueError("Scale export and catalogue image IDs differ")
    replay = finalize(table, *legend_rules(training_rows(labels)))
    pd.testing.assert_frame_equal(replay, table[COLUMNS], check_dtype=False, rtol=1e-10)
    return replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scales", type=Path, default=ROOT / "data/scale_auto.csv")
    parser.add_argument(
        "--out", type=Path, help="Write a separate candidate CSV instead of verifying"
    )
    args = parser.parse_args()
    labels = pd.read_csv(ROOT / "data/WL_digitalized_new.csv")
    raw = pd.read_csv(args.scales)
    if args.out:
        result = finalize(raw, *legend_rules(training_rows(labels)))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.out, index=False, mode="x")
    else:
        result = verify_export(raw, labels, pd.read_csv(ROOT / "data/mor_dig.csv"))
    print(f"Stored readings: {(~result.check).sum()}/{len(result)} accepted")


if __name__ == "__main__":
    main()
