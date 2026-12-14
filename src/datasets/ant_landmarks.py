"""
Dataset for Option 2: predicting the two Weber's length (WL) landmarks.

Annotations come from `digitalize.R` (exported as data/WL_digitalized.csv).
Three fixes are applied to the raw R coordinates:

1. Y axis flip. R plots images with the origin at the bottom-left, so
   y_image = height - y_R. (Checked visually: without the flip the WL
   line falls below the ant.)
2. Point order. ~4% of rows were clicked back-to-front. Points are sorted
   so that point 1 is always the left (anterior) one.
3. Broken rows. Rows with a WL shorter than `min_wl_px` pixels (clicks on
   the same spot) are dropped in the original release. The expanded
   release requires every row and photograph before splitting.
"""

import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.datasets.base_dataset import BaseDataset
from src.utils.io_utils import ROOT_PATH

logger = logging.getLogger(__name__)

PARTS = ("train", "val", "test")


def validate_expanded_ids(labels):
    """The seed-42 permutation indexes the original sequence of 804 filenames."""
    if "image" not in labels or len(labels) != 804 or labels.image.nunique() != 804:
        raise ValueError("Expected 804 unique expanded annotation image IDs")
    digest = hashlib.sha256("\n".join(labels.image.astype(str)).encode()).hexdigest()
    if digest != "3059d6d51fbb4d8f055a08326c691820584c52fece4c4e11b1d1b0c899537054":
        raise ValueError(
            "The expanded annotation image IDs or their order have changed"
        )


def split_indices(n, split=(0.7, 0.15, 0.15), split_seed=42):
    """Seeded permutation and slice bounds in the order of usable CSV rows."""
    rng = np.random.default_rng(split_seed)
    order = rng.permutation(n)
    n_train = int(round(split[0] * n))
    n_val = int(round(split[1] * n))
    bounds = {
        "train": (0, n_train),
        "val": (n_train, n_train + n_val),
        "test": (n_train + n_val, n),
    }
    return order, bounds


def cv_fold_ids(values, n_folds, seed):
    """
    Deterministic fold assignment stratified by `values` (here WL in mm).

    Items are sorted by value and cut into consecutive blocks of n_folds;
    inside each block the folds are assigned in a seeded random order. Every
    fold therefore covers the whole WL range and fold sizes differ by <= 1.
    Identical to the code the cv_resnet34_s1_f* runs were trained with.

    Returns:
        fold_ids (np.ndarray[int]): fold of each item, same order as values.
    """
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    order = np.argsort(values, kind="stable")
    fold_ids = np.empty(len(values), dtype=int)
    for start in range(0, len(values), n_folds):
        block = order[start : start + n_folds]
        fold_ids[block] = rng.permutation(n_folds)[: len(block)]
    return fold_ids


def load_annotations(annotations_path, images_dir, min_wl_px=50.0):
    """
    Read the digitalize.R export and apply the three fixes of the module
    docstring (Y flip, left point first, drop broken rows).

    Args:
        annotations_path (str | Path): CSV exported from digitalize.R.
        images_dir (str | Path): folder with the original images (needed
            for the image height of the Y flip).
        min_wl_px (float): drop annotations shorter than this.
    Returns:
        index (list[dict]): one record per valid annotation, in CSV order.
        n_dropped (int): rows without an image or with a broken annotation.
    """
    images_dir = Path(images_dir)
    df = pd.read_csv(annotations_path)
    expanded = (
        Path(annotations_path).name == "WL_digitalized_new.csv" or "original_500" in df
    )
    if expanded:
        validate_expanded_ids(df)

    index = []
    n_dropped = 0
    for row in df.itertuples(index=False):
        path = images_dir / row.image
        if not path.is_file():
            if expanded:
                raise FileNotFoundError(f"Missing required expanded photograph: {path}")
            n_dropped += 1
            continue
        with Image.open(path) as img:  # reads the header only
            width, height = img.size

        # 1. flip Y (R origin is bottom-left)
        p1 = (row.X1_WL, height - row.Y1_WL)
        p2 = (row.X2_WL, height - row.Y2_WL)
        # 2. left (anterior) point first
        p1, p2 = sorted([p1, p2])

        wl_px = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
        scale_px = float(
            np.hypot(row.X2_scale - row.X1_scale, row.Y2_scale - row.Y1_scale)
        )
        # 3. drop broken annotations
        if (
            not np.isfinite([wl_px, scale_px, row.scale]).all()
            or wl_px < min_wl_px
            or scale_px <= 0
            or not row.scale > 0
        ):
            if expanded:
                raise ValueError(f"Unusable expanded annotation for {row.image}")
            n_dropped += 1
            continue

        px_per_mm = scale_px / float(row.scale)
        wl_mm = wl_px / px_per_mm
        index.append(
            {
                "path": str(path),
                "label": wl_mm,  # required by BaseDataset
                "image_name": row.image,
                "width": width,
                "height": height,
                "landmarks_px": [p1[0], p1[1], p2[0], p2[1]],
                "px_per_mm": px_per_mm,
                "wl_mm": wl_mm,
            }
        )
    return index, n_dropped


def load_image(path, img_size):
    """
    Network input of one image: RGB, resized to img_size x img_size,
    (3, S, S) float in [0, 1]. Instance transforms (normalization) are not
    applied here.
    """
    with Image.open(path) as img:
        img = img.convert("RGB").resize((img_size, img_size), Image.BILINEAR)
        image = torch.from_numpy(np.asarray(img).copy())
    return image.permute(2, 0, 1).float() / 255.0


class AntLandmarkDataset(BaseDataset):
    """
    Each item is a dict:
        image        (3, S, S) float in [0, 1], resized to img_size x img_size
        landmarks    (4,) [x1, y1, x2, y2] normalized to [0, 1] by the
                     ORIGINAL width/height (so they survive the resize)
        orig_size    (2,) [width, height] of the original image, in pixels
        px_per_mm    ()   from the manually digitalized scale bar
        wl_mm        ()   ground-truth Weber's length in mm
        image_name   str
    """

    def __init__(
        self,
        part,
        annotations_path="data/WL_digitalized.csv",
        images_dir="data/images/original",
        img_size=384,
        split=(0.7, 0.15, 0.15),
        split_seed=42,
        min_wl_px=50.0,
        joint_transform=None,
        n_folds=None,
        fold=0,
        *args,
        **kwargs,
    ):
        """
        Args:
            part (str): "train", "val" or "test".
            annotations_path (str): CSV exported from digitalize.R,
                relative to the project root.
            images_dir (str): folder with the original images.
            img_size (int): side of the square network input.
            split (tuple[float]): train/val/test fractions. The brief says
                there is one specimen per species, so a random split is
                also a split by species.
            split_seed (int): seed of the split. Keep it fixed so train,
                val and test never overlap.
            min_wl_px (float): drop annotations shorter than this.
            joint_transform: optional image+landmark transform (train only).
            n_folds (int | None): if set, k-fold cross-validation over the
                union of the fixed train and val parts. The fixed test part
                is unchanged and never enters any fold. Folds are
                stratified by WL (see `cv_fold_ids`).
            fold (int): which fold is "val" (0 <= fold < n_folds); "train"
                is every other fold.
        """
        assert part in PARTS, f"part must be one of {PARTS}, got {part}"
        assert abs(sum(split) - 1) < 1e-6, "split fractions must sum to 1"

        self.part = part
        self.joint_transform = joint_transform if part == "train" else None
        self.img_size = int(img_size)
        self.images_dir = ROOT_PATH / images_dir

        if n_folds is not None:
            assert int(n_folds) >= 2, "n_folds must be >= 2"
            assert 0 <= int(fold) < int(n_folds), "fold out of range"
        self.n_folds = None if n_folds is None else int(n_folds)
        self.fold = int(fold)

        index = self._create_index(
            ROOT_PATH / annotations_path, part, split, split_seed, min_wl_px
        )
        super().__init__(index, *args, **kwargs)

    def _create_index(self, annotations_path, part, split, split_seed, min_wl_px):
        index, n_dropped = load_annotations(
            annotations_path, self.images_dir, min_wl_px
        )

        # deterministic split, identical for every part
        order, bounds = split_indices(len(index), split, split_seed)
        if self.n_folds is None or part == "test":
            start, end = bounds[part]
            part_index = [index[i] for i in order[start:end]]
        else:
            pool = [index[i] for i in order[: bounds["val"][1]]]  # train + val
            fold_ids = cv_fold_ids([r["wl_mm"] for r in pool], self.n_folds, split_seed)
            in_val = fold_ids == self.fold
            keep = in_val if part == "val" else ~in_val
            part_index = [r for r, k in zip(pool, keep) if k]

        cv_info = (
            "" if self.n_folds is None else f" [cv fold {self.fold}/{self.n_folds}]"
        )
        logger.info(
            f"AntLandmarkDataset[{part}]{cv_info}: {len(part_index)} images "
            f"({len(index)} valid, {n_dropped} dropped)"
        )
        return part_index

    def annotation(self, ind):
        """Unaugmented landmarks, original dimensions and scale, without loading pixels."""
        record = self._index[ind]
        width, height = record["width"], record["height"]
        size = torch.tensor([width, height], dtype=torch.float32)
        return {
            "landmarks": torch.tensor(record["landmarks_px"], dtype=torch.float32)
            / size.repeat(2),
            "orig_size": size,
            "px_per_mm": torch.tensor(record["px_per_mm"], dtype=torch.float32),
            "wl_mm": torch.tensor(record["wl_mm"], dtype=torch.float32),
            "image_name": record["image_name"],
        }

    def __getitem__(self, ind):
        instance_data = self.annotation(ind)
        instance_data["image"] = load_image(self._index[ind]["path"], self.img_size)
        if self.joint_transform is not None:
            instance_data = self.joint_transform(instance_data)
        return self.preprocess_data(instance_data)
