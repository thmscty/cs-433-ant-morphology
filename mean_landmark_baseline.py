"""Fit the mean normalized WL endpoints on training ants and export validation predictions."""

import argparse

import pandas as pd
import torch

from src.datasets.ant_landmarks import AntLandmarkDataset
from src.metrics.wl_metrics import landmarks_to_px, predicted_wl_mm
from src.utils.io_utils import ROOT_PATH


def fit_mean_landmarks(train):
    """Fit one (x1, y1, x2, y2) vector from the unaugmented training annotations."""
    if train.part != "train" or len(train) == 0:
        raise ValueError("Fit the mean landmarks on a nonempty training split.")
    return torch.stack(
        [train.annotation(i)["landmarks"] for i in range(len(train))]
    ).mean(0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations",
        default="data/WL_digitalized_new.csv",
        help="digitalize.R export",
    )
    parser.add_argument(
        "--name", default="final804_mean", help="export folder under data/saved/"
    )
    args = parser.parse_args(argv)

    train = AntLandmarkDataset(part="train", annotations_path=args.annotations)
    mean = fit_mean_landmarks(train)
    val = AntLandmarkDataset(part="val", annotations_path=args.annotations)
    annotations = [val.annotation(i) for i in range(len(val))]
    sizes = torch.stack([a["orig_size"] for a in annotations])
    scales = torch.stack([a["px_per_mm"] for a in annotations])

    predictions = mean.expand(len(val), -1)
    points = landmarks_to_px(predictions, sizes).reshape(-1, 4)
    table = pd.DataFrame(
        points.numpy(), columns=["pred_x1", "pred_y1", "pred_x2", "pred_y2"]
    )
    table.insert(0, "image", [a["image_name"] for a in annotations])
    table["pred_wl_mm"] = predicted_wl_mm(predictions, sizes, scales).numpy()
    table["true_wl_mm"] = [a["wl_mm"].item() for a in annotations]
    table["abs_err_mm"] = (table.pred_wl_mm - table.true_wl_mm).abs()

    path = ROOT_PATH / "data/saved" / args.name / "val/predictions.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print(
        f"Mean normalized landmarks from {len(train)} training images: {mean.tolist()}"
    )
    print(
        f"Validation length MAE: {table.abs_err_mm.mean():.4f} mm ({len(val)} images)"
    )
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
