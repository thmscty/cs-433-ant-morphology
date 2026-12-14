"""
Review predictions on new photographs against independent reference tables.

The image's own mor_dig row (species, TL, WL) is not used. This script only
needs the image and, optionally, its genus (or species) and
scale. It compares the prediction with reference tables built once from
mor_dig + the WL annotations (`build-references`), per genus when the genus
is known and has enough reference rows, otherwise globally.

Two subcommands:

    # 1. once: reference tables -> outputs/analysis/flag_references/
    python scripts/flag_new_images.py build-references --runs cv_heatmap_s1

    # 2. any folder of images (+ optional CSV: image, genus or species, px_per_mm)
    python scripts/flag_new_images.py flag --images-dir path/to/images \
        --csv path/to/meta.csv --out-name new_batch

Checks (each records the reference level it used: genus / global / none, or
model / none for D and E):

A  WL vs genus range: robust z of log(pred WL mm) against the mor_dig WL of the
   genus (global if the genus is unknown or too small). Needs a scale.
   pred WL / reference median WL > 5 or < 0.3 marks a candidate scale_error.
B  WL / body length: pred WL px / body length px against true WL px / body
   length px of the annotated images. The body length is the extent of the
   ant along its main axis, from all nonzero labels in the segmentation
   mask when one exists, otherwise from a simple foreground segmentation
   (oriented bounding box of the largest foreground blob). The two sources
   have separate references because the foreground box includes legs,
   antennae and the mount. Works without a scale.
D  Fold spread: mean distance of the fold endpoints to the median endpoint,
   divided by the image diagonal, against the spread of the same models on
   unannotated reference images (`model` level).
E  Heatmap models only: peak confidence (softmax probability of each
   heatmap's peak, minimum of the two endpoints) too LOW, or flip
   inconsistency (distance between the prediction and the prediction on the
   mirrored image mapped back, / diagonal) too HIGH.

Robust z = 0.6745 (x - median) / MAD, with MAD floored at
--mad-floor * |median| except for A. A and B are two-sided; D, E are one-sided.
flag_level: scale_error (A ratio beyond the limits against a genus-level
reference while the pixel checks B, D, E are clean), high (>= 2 checks),
review (1), ok (0).

Output: outputs/analysis/<out_name>/flags.csv (one row per image).
"""

import argparse
import re
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MAD_TO_SIGMA = 0.6745  # robust z = 0.6745 * (x - median) / MAD
EXT_RE = re.compile(r"\.jpe?g$", flags=re.IGNORECASE)
KEY_RE = re.compile(r"\.(jpe?g|png|tiff?)$", flags=re.IGNORECASE)
REF_DIR = Path("outputs/analysis/flag_references")
DATA_REF_FILE = "references.csv"
BODY_FILE = "body_lengths.csv"
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
COORDS = ("x1", "y1", "x2", "y2")
FLAGS = {
    "A": "flag_A_wl_range",
    "B": "flag_B_wl_body",
    "D": "flag_D_fold_spread",
    "E": "flag_E_heatmap",
}


def strip_ext(name):
    """`casent0001_p_1.jpg` -> `casent0001_p_1` (mor_dig has no extension)."""
    return EXT_RE.sub("", str(name))


def genus_of(species):
    """Genus = first word of the species name."""
    return str(species).split()[0]


def image_key(name):
    """Image name without an image extension (mor_dig has none)."""
    return KEY_RE.sub("", str(name))


# ------------------------------------------------------------ body length


def mask_axes(mask, max_points=20000, seed=0):
    """
    Use the same sampled principal axes for measurement and plotting.
    """
    ys, xs = np.nonzero(np.asarray(mask))
    if len(xs) < 2:
        return None
    pts = np.stack([xs, ys], axis=1).astype(float)
    centre = pts.mean(axis=0)
    pts -= centre
    sample = pts
    if len(pts) > max_points:
        idx = np.random.default_rng(seed).choice(len(pts), max_points, replace=False)
        sample = pts[idx]
    _, _, vt = np.linalg.svd(sample, full_matrices=False)
    return pts, centre, vt


def principal_extent(mask, max_points=20000, seed=0):
    """Full mask extent (px) along the estimated first principal axis."""
    axes = mask_axes(mask, max_points, seed)
    if axes is None:
        return np.nan
    pts, _, vt = axes
    proj = pts @ vt[0]
    return float(proj.max() - proj.min())


def mask_body_length(mask_path, image_path):
    """Body length (px) from a label mask: every label > 0 is the ant."""
    from PIL import Image

    with Image.open(image_path) as photo, Image.open(mask_path) as img:
        if img.format != "PNG" or len(img.getbands()) != 1 or img.size != photo.size:
            raise ValueError(
                f"{mask_path}: expected a single-channel PNG at original size "
                f"{photo.size} for {image_path}, got {img.mode} {img.size}"
            )
        return principal_extent(np.asarray(img) > 0)


def _otsu(values, bins=256):
    hist, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (m0[-1] * w0 / w0[-1] - m0) ** 2 / (w0 * w1)
    return centers[np.nanargmax(between)]


def largest_component(mask):
    """Largest 4-connected component of a (small) binary mask."""
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    best_size, best_label, current = 0, 0, 0
    for y0, x0 in zip(*np.nonzero(mask)):
        if labels[y0, x0]:
            continue
        current += 1
        labels[y0, x0] = current
        queue, size = deque([(y0, x0)]), 0
        while queue:
            y, x = queue.popleft()
            size += 1
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not labels[yy, xx]:
                    labels[yy, xx] = current
                    queue.append((yy, xx))
        if size > best_size:
            best_size, best_label = size, current
    return labels == best_label if best_label else mask


def foreground_mask(rgb, min_threshold=25.0):
    """
    Simple foreground of a specimen photo (H, W, 3): distance to the most
    frequent (background) colour, Otsu threshold, 3x3 closing, largest blob.
    """
    from PIL import Image, ImageFilter

    a = np.asarray(rgb, dtype=float)
    q = (a // 16).astype(int)
    key = q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]
    values, counts = np.unique(key, return_counts=True)
    background = a[key == values[counts.argmax()]].mean(axis=0)
    dist = np.linalg.norm(a - background, axis=2)
    fg = dist > max(_otsu(dist), min_threshold)
    img = Image.fromarray(fg.astype(np.uint8) * 255)
    img = img.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    fg = np.asarray(img) > 0
    if not fg.any():
        return fg
    return largest_component(fg)


def bbox_body_length(image_path, size=256, min_fraction=0.02):
    """
    Body length (px, original resolution) from foreground_mask on a
    thumbnail. NaN when the blob covers less than `min_fraction` of the
    thumbnail (segmentation failed).
    """
    from PIL import Image

    with Image.open(image_path) as img:
        width = img.size[0]
        img = img.convert("RGB")
        img.thumbnail((size, size))
        rgb = np.asarray(img)
    fg = foreground_mask(rgb)
    if fg.mean() < min_fraction:
        return np.nan
    return principal_extent(fg) * width / rgb.shape[1]


def body_lengths(names, images_dir, masks_dir=None, use_masks=True, mask_only=False):
    """
    body_px and body_source ("mask" / "bbox" / "none") for every image.
    A mask is <masks_dir>/<name without extension>.png. The foreground box
    is the fallback unless `mask_only`.
    """
    rows = []
    for name in names:
        mask_path = Path(masks_dir) / f"{image_key(name)}.png" if masks_dir else None
        length, source = np.nan, "none"
        if use_masks and mask_path is not None and mask_path.exists():
            length, source = (
                mask_body_length(mask_path, Path(images_dir) / name),
                "mask",
            )
        if not np.isfinite(length) and not mask_only:
            length = bbox_body_length(Path(images_dir) / name)
            source = "bbox" if np.isfinite(length) else "none"
        rows.append({"image": name, "body_px": length, "body_source": source})
    return pd.DataFrame(rows)


# ------------------------------------------------------------- references


def group_stats(quantity, values, genera=None):
    """Rows (quantity, level, genus, n, median, mad): global + one per genus."""
    values = np.asarray(values, dtype=float)
    keep = np.isfinite(values)
    rows = []

    def row(level, genus, v):
        median = float(np.median(v)) if len(v) else np.nan
        mad = float(np.median(np.abs(v - median))) if len(v) else np.nan
        return {
            "quantity": quantity,
            "level": level,
            "genus": genus,
            "n": int(len(v)),
            "median": median,
            "mad": mad,
        }

    rows.append(row("global", "", values[keep]))
    if genera is not None:
        genera = np.asarray(genera, dtype=object)
        for genus in sorted({g for g in genera[keep] if isinstance(g, str)}):
            rows.append(row("genus", genus, values[keep & (genera == genus)]))
    return rows


def annotated_table(annotations_path, images_dir, mor_dig):
    """Annotated images: true WL in px, size, genus (may be NaN)."""
    from src.datasets.ant_landmarks import load_annotations

    records, _ = load_annotations(annotations_path, images_dir)
    lm = np.array([r["landmarks_px"] for r in records], dtype=float)
    df = pd.DataFrame(
        {
            "image": [r["image_name"] for r in records],
            "width": [r["width"] for r in records],
            "height": [r["height"] for r in records],
            "true_wl_px": np.hypot(lm[:, 2] - lm[:, 0], lm[:, 3] - lm[:, 1]),
        }
    )
    genus = mor_dig.assign(key=mor_dig["image"].map(strip_ext))
    genus["genus"] = genus["species"].map(genus_of)
    df["key"] = df["image"].map(strip_ext)
    df = df.merge(genus[["key", "genus"]], on="key", how="left")
    return df.drop(columns="key")


def build_data_references(mor_dig, annotated, body, exclude=()):
    """
    Data reference table (long format). `exclude`: image names (with or
    without extension) left out of every reference, to validate on images
    while pretending they are new.

      log_wl_mm        log of mor_dig WL, per genus
      wl_body_mask     true WL px / mask body length px of annotated images
      wl_body_bbox     true WL px / foreground body length px
    """
    excluded = {image_key(n) for n in exclude}
    md = mor_dig[~mor_dig["image"].map(image_key).isin(excluded)]
    md = md[md["WL"] > 0]
    rows = group_stats("log_wl_mm", np.log(md["WL"]), md["species"].map(genus_of))

    ann = annotated[~annotated["image"].map(image_key).isin(excluded)]
    ann = ann.merge(body, on="image", how="left")
    for source in ("mask", "bbox"):
        rows += group_stats(
            f"wl_body_{source}",
            ann["true_wl_px"] / ann[f"body_{source}_px"],
            ann["genus"],
        )
    return pd.DataFrame(rows)


def build_model_references(preds, sizes):
    """
    Global reference of D and E values from predictions on unannotated
    images. `<q>@ens` uses the 5-model averages (normal use); `<q>@1` pools
    the values of single models (used when only one model predicts, as in
    the out-of-fold validation).
    """
    diag = np.hypot(sizes[:, 0], sizes[:, 1])
    rows = []
    if preds["points"].shape[0] > 1:
        _, spread = ensemble_points(preds["points"])
        rows += group_stats("fold_spread_rel@ens", spread / diag)
    if preds.get("confidence") is not None:
        conf = preds["confidence"]
        rows += group_stats("confidence@ens", conf.mean(axis=0))
        rows += group_stats("confidence@1", conf.ravel())
    if preds.get("flip_points") is not None:
        dist = flip_distance(preds["points"], preds["flip_points"]) / diag[None]
        rows += group_stats("flip_rel@ens", dist.mean(axis=0))
        rows += group_stats("flip_rel@1", dist.ravel())
    return pd.DataFrame(rows)


def _quantity_index(refs, quantity):
    """(genus -> (n, median, mad), global (n, median, mad) or None)."""
    if refs is None or len(refs) == 0:
        return {}, None
    q = refs[refs["quantity"] == quantity]
    genus = {
        r.genus: (int(r.n), r.median, r.mad)
        for r in q[q["level"] == "genus"].itertuples(index=False)
    }
    glob = q[q["level"] == "global"]
    g = glob.iloc[0] if len(glob) else None
    return genus, (int(g["n"]), g["median"], g["mad"]) if g is not None else None


def _pick(index, genus, min_count):
    by_genus, glob = index
    if isinstance(genus, str) and genus in by_genus and by_genus[genus][0] >= min_count:
        n, median, mad = by_genus[genus]
        return median, mad, "genus", n
    if glob is not None and glob[0] >= min_count:
        n, median, mad = glob
        return median, mad, "global", n
    return np.nan, np.nan, "none", 0


def lookup(refs, quantity, genus, min_count):
    """(median, mad, level, n): genus row if large enough, else global, else none."""
    return _pick(_quantity_index(refs, quantity), genus, min_count)


def z_from_stats(value, median, mad, mad_floor):
    """Robust z with the floored MAD; NaN if undefined."""
    mad = max(mad, mad_floor * abs(median)) if np.isfinite(mad) else np.nan
    if not np.isfinite(mad) or mad == 0 or not np.isfinite(value):
        return np.nan
    return MAD_TO_SIGMA * (value - median) / mad


def reference_z(values, genera, refs, quantity, min_count, mad_floor):
    """Per-image z, reference level and reference median."""
    index = _quantity_index(refs, quantity)
    z, level, med = [], [], []
    for value, genus in zip(values, genera):
        m, mad, lev, _ = _pick(index, genus, min_count)
        zi = z_from_stats(value, m, mad, mad_floor)
        z.append(zi)
        level.append(lev if np.isfinite(value) else "none")
        med.append(m)
    return np.array(z, dtype=float), np.array(level, dtype=object), np.array(med)


# ------------------------------------------------------------ predictions


def left_first(points):
    """(..., 4) [x1, y1, x2, y2] with the left point first."""
    p = np.array(points, dtype=float)
    swap = (p[..., 0] > p[..., 2]) | (
        (p[..., 0] == p[..., 2]) & (p[..., 1] > p[..., 3])
    )
    p[swap] = p[swap][..., [2, 3, 0, 1]]
    return p


def ensemble_points(fold_points):
    """Coordinate-wise median of (k, n, 4) points and mean distance to it."""
    fold_points = left_first(fold_points)
    median = np.median(fold_points, axis=0)
    d1 = np.hypot(*(fold_points[..., :2] - median[None, :, :2]).transpose(2, 0, 1))
    d2 = np.hypot(*(fold_points[..., 2:] - median[None, :, 2:]).transpose(2, 0, 1))
    return median, ((d1 + d2) / 2).mean(axis=0)


def unflip(points):
    """Normalized points predicted on a horizontally mirrored image -> original."""
    p = np.array(points, dtype=float)
    p[..., 0] = 1.0 - p[..., 0]
    p[..., 2] = 1.0 - p[..., 2]
    return p


def flip_distance(points, flip_points):
    """(k, n) mean endpoint distance between original and un-flipped predictions."""
    a, b = left_first(points), left_first(flip_points)
    d1 = np.hypot(*(a[..., :2] - b[..., :2]).transpose(2, 0, 1))
    d2 = np.hypot(*(a[..., 2:] - b[..., 2:]).transpose(2, 0, 1))
    return (d1 + d2) / 2


def heatmap_confidence(logits):
    """Softmax probability at each heatmap's peak; minimum over endpoints."""
    import torch

    prob = torch.softmax(logits.flatten(2).float(), dim=-1)
    return prob.max(dim=-1).values.min(dim=-1).values


def predict_images(paths, run_dirs, device, batch_size=16, flip=True, log_every=20):
    """
    Predictions of every model on every image.

    Returns dict: sizes (n, 2) [w, h]; points (k, n, 4) pixels;
    confidence (k, n) or None (not a heatmap model); flip_points (k, n, 4)
    pixels or None.
    """
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from PIL import Image

    from scripts.predict_oof import load_fold_model
    from src.datasets.ant_landmarks import load_image

    cfg = OmegaConf.load(run_dirs[0] / "config.yaml")
    img_size = int(cfg.img_size)
    normalize = instantiate(cfg.transforms.instance_transforms.inference)["image"]
    for run_dir in run_dirs[1:]:
        if int(OmegaConf.load(run_dir / "config.yaml").img_size) != img_size:
            raise ValueError("models use different input sizes")
    models = [load_fold_model(run_dir, device)[0] for run_dir in run_dirs]

    n, k = len(paths), len(models)
    sizes = np.empty((n, 2))
    points = np.empty((k, n, 4))
    flips = np.empty((k, n, 4)) if flip else None
    conf = np.empty((k, n))
    is_heatmap = True
    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch = paths[start : start + batch_size]
            images = []
            for j, path in enumerate(batch):
                with Image.open(path) as img:
                    sizes[start + j] = img.size
                images.append(normalize(load_image(path, img_size)))
            images = torch.stack(images).to(device)
            sl = slice(start, start + len(batch))
            for i, model in enumerate(models):
                out = model(image=images)
                points[i, sl] = out["pred_landmarks"].cpu().numpy()
                if "heatmap_logits" in out:
                    conf[i, sl] = (
                        heatmap_confidence(out["heatmap_logits"]).cpu().numpy()
                    )
                else:
                    is_heatmap = False
                if flip:
                    mirrored = model(image=images.flip(-1))["pred_landmarks"]
                    flips[i, sl] = unflip(mirrored.cpu().numpy())
            if log_every and (start // batch_size) % log_every == 0:
                print(f"  {start + len(batch)} / {n}", flush=True)
    scale = np.concatenate([sizes, sizes], axis=1)[None]
    return {
        "sizes": sizes,
        "points": points * scale,
        "confidence": conf if is_heatmap else None,
        "flip_points": flips * scale if flip else None,
    }


def prediction_table(names, preds):
    """One row per image: ensemble prediction, fold points, D and E values."""
    sizes, points = preds["sizes"], preds["points"]
    w, h = sizes[:, 0], sizes[:, 1]
    diag = np.hypot(w, h)
    median, spread = ensemble_points(points)
    df = pd.DataFrame({"image": list(names), "width": w, "height": h})
    for i, c in enumerate(COORDS):
        df[f"pred_{c}"] = median[:, i]
    df["pred_wl_px"] = np.hypot(
        median[:, 2] - median[:, 0], median[:, 3] - median[:, 1]
    )
    k = points.shape[0]
    df["n_models"] = k
    df["fold_spread_px"] = spread if k > 1 else np.nan
    df["fold_spread_rel"] = df["fold_spread_px"] / diag
    df["confidence"] = (
        preds["confidence"].mean(axis=0)
        if preds.get("confidence") is not None
        else np.nan
    )
    if preds.get("flip_points") is not None:
        dist = flip_distance(points, preds["flip_points"]).mean(axis=0)
        df["flip_px"] = dist
        df["flip_rel"] = dist / diag
    else:
        df["flip_px"] = df["flip_rel"] = np.nan
    ordered = left_first(points)
    for i in range(k):
        for j, c in enumerate(COORDS):
            df[f"fold{i}_{c}"] = ordered[i, :, j]
    return df


# ------------------------------------------------------------------ checks


def check_wl_range(df, refs, z_thr, min_count, ratio_high, ratio_low):
    """Check A: log(pred WL mm) vs genus/global mor_dig WL."""
    df["pred_wl_mm"] = df["pred_wl_px"] / df["px_per_mm"]
    z, level, median = reference_z(
        np.log(df["pred_wl_mm"].where(df["pred_wl_mm"] > 0)),
        df["genus"],
        refs,
        "log_wl_mm",
        min_count,
        0.0,
    )
    df["ref_wl_mm"] = np.exp(median)
    df["z_wl"] = z
    df["check_A_level"] = level
    df["check_A_status"] = np.select(
        [df["pred_wl_mm"].isna(), np.isfinite(z)], ["no_scale", "scored"], "not_scored"
    )
    df["flag_A_wl_range"] = np.abs(np.nan_to_num(z)) > z_thr
    df["wl_ratio_ref"] = df["pred_wl_mm"] / df["ref_wl_mm"]
    # a scale error needs the genus range: the global one is too wide
    df["off_scale"] = (df["check_A_level"] == "genus") & (
        (df["wl_ratio_ref"] > ratio_high) | (df["wl_ratio_ref"] < ratio_low)
    )
    return df


def check_wl_body(df, refs, z_thr, min_count, mad_floor):
    """Check B: pred WL px / body px vs the reference of the same body source."""
    df["wl_body_ratio"] = df["pred_wl_px"] / df["body_px"]
    z = np.full(len(df), np.nan)
    level = np.full(len(df), "none", dtype=object)
    for source in ("mask", "bbox"):
        sel = (df["body_source"] == source).to_numpy()
        if sel.any():
            z[sel], level[sel], _ = reference_z(
                df.loc[sel, "wl_body_ratio"],
                df.loc[sel, "genus"],
                refs,
                f"wl_body_{source}",
                min_count,
                mad_floor,
            )
    df["z_wl_body"] = z
    df["check_B_level"] = np.where(np.isfinite(z), level, "none")
    df["flag_B_wl_body"] = np.abs(np.nan_to_num(z)) > z_thr
    return df


def one_sided(df, value_col, model_refs, quantity, z_thr, min_count, mad_floor, sign):
    """z of one model quantity against frozen statistics for this run."""
    values = df[value_col].to_numpy(dtype=float)
    if not np.isfinite(values).any():
        return np.full(len(df), np.nan), "not_available", np.zeros(len(df), bool)
    z, _, _ = reference_z(
        values, [None] * len(df), model_refs, quantity, min_count, mad_floor
    )
    level = np.where(np.isfinite(z), "model", "none")
    return z, level, sign * np.nan_to_num(z) > z_thr


def check_fold_spread_new(df, model_refs, z_thr, min_count, mad_floor):
    """Check D: fold spread / diagonal, high is bad."""
    z, level, flag = one_sided(
        df,
        "fold_spread_rel",
        model_refs,
        "fold_spread_rel@ens",
        z_thr,
        min_count,
        mad_floor,
        +1,
    )
    df["z_fold_spread"] = z
    df["check_D_level"] = level
    df["flag_D_fold_spread"] = flag
    return df


def check_heatmap(df, model_refs, z_thr, min_count, mad_floor, *, heatmap=True):
    """
    Check E (heatmap models only): low peak confidence or high flip
    inconsistency. flip_rel is NaN (flip part not_available) for models not
    trained with horizontal flips: they fail on mirrored ants anyway.
    """
    suffix = "@ens" if (df["n_models"] > 1).all() else "@1"
    zc, lc, fc = one_sided(
        df,
        "confidence",
        model_refs,
        f"confidence{suffix}",
        z_thr,
        min_count,
        mad_floor,
        -1,
    )
    if not heatmap:
        zf, lf, ff = np.full(len(df), np.nan), "not_available", np.zeros(len(df), bool)
    else:
        zf, lf, ff = one_sided(
            df,
            "flip_rel",
            model_refs,
            f"flip_rel{suffix}",
            z_thr,
            min_count,
            mad_floor,
            +1,
        )
    df["z_confidence"] = zc
    df["z_flip"] = zf
    df["flag_E_confidence"] = fc
    df["flag_E_flip"] = ff
    df["check_E_level"] = lc
    df["check_E_flip_level"] = lf
    df["flag_E_heatmap"] = fc | ff
    return df


def pixel_scores_available(df, *, heatmap, flip):
    available = np.isfinite(df.z_wl_body)
    available &= (df.n_models == 1) | np.isfinite(df.z_fold_spread)
    if heatmap:
        available &= np.isfinite(df.z_confidence)
        if flip:
            available &= np.isfinite(df.z_flip)
    return available


def combine_new(df, *, heatmap=True, flip=True):
    """
    checks_fired, n_checks, flag_any and flag_level.

    scale_error needs the pixel-only checks B, D and E to be clean: a wrong
    scale cannot make them fire, so if one does the landmarks themselves
    look wrong.
    """
    cols = list(FLAGS.values())
    df[cols] = df[cols].fillna(False).astype(bool)
    df["checks_fired"] = [
        "".join(k for k, c in FLAGS.items() if row[c]) or "-"
        for _, row in df[cols].iterrows()
    ]
    df["n_checks"] = df[cols].sum(axis=1)
    pixels_ok = pixel_scores_available(df, heatmap=heatmap, flip=flip) & ~(
        df["flag_B_wl_body"] | df["flag_D_fold_spread"] | df["flag_E_heatmap"]
    )
    df["flag_level"] = np.select(
        [
            df["off_scale"].fillna(False) & pixels_ok,
            df["n_checks"] >= 2,
            df["n_checks"] == 1,
        ],
        ["scale_error", "high", "review"],
        "ok",
    )
    df["flag_any"] = df.flag_level.ne("ok")
    return df


def review_decisions(df, *, heatmap=True, flip=True):
    """Keep missing inputs separate from statistical alarms. D needs multiple models."""
    missing = ~np.isfinite(df.px_per_mm) | (df.px_per_mm <= 0)
    unavailable = ~pixel_scores_available(df, heatmap=heatmap, flip=flip)
    unavailable |= ~missing & ~np.isfinite(df.z_wl)
    flagged = df.flag_level.isin(["review", "high", "scale_error"])
    unavailable |= ~(flagged | df.flag_level.eq("ok")) | ~np.isfinite(df.pred_wl_px)
    unavailable |= ~missing & (~np.isfinite(df.pred_wl_mm) | (df.pred_wl_mm <= 0))
    review = missing | flagged | unavailable
    return df.assign(
        missing_scale=missing,
        qc_unavailable=unavailable,
        needs_review=review,
        accepted_wl_mm=df.pred_wl_mm.where(~review),
    )


def flag_table(pred, meta, body, refs, model_refs, args, *, heatmap=True, flip=True):
    """
    All checks on a prediction table. `meta`: image, genus, px_per_mm
    (NaN allowed). `body`: image, body_px, body_source.
    """
    df = pred.merge(meta, on="image", how="left", validate="one_to_one").merge(
        body, on="image", how="left", validate="one_to_one"
    )
    df["body_source"] = df["body_source"].fillna("none")
    df["genus"] = df["genus"].astype(object).where(df["genus"].notna(), None)
    df = check_wl_range(
        df,
        refs,
        args.z_threshold,
        args.min_genus_size,
        args.scale_ratio_high,
        args.scale_ratio_low,
    )
    df = check_wl_body(df, refs, args.z_threshold, args.min_genus_size, args.mad_floor)
    df = check_fold_spread_new(
        df,
        model_refs,
        args.z_threshold,
        args.min_genus_size,
        args.mad_floor,
    )
    df = check_heatmap(
        df,
        model_refs,
        args.z_threshold,
        args.min_genus_size,
        args.mad_floor,
        heatmap=heatmap,
    )
    return combine_new(df, heatmap=heatmap, flip=flip)


OUTPUT_COLUMNS = [
    "image",
    "genus",
    "width",
    "height",
    "px_per_mm",
    "pred_x1",
    "pred_y1",
    "pred_x2",
    "pred_y2",
    "pred_wl_px",
    "pred_wl_mm",
    "n_models",
    "body_px",
    "body_source",
    "ref_wl_mm",
    "wl_ratio_ref",
    "z_wl",
    "check_A_status",
    "check_A_level",
    "wl_body_ratio",
    "z_wl_body",
    "check_B_level",
    "fold_spread_px",
    "fold_spread_rel",
    "z_fold_spread",
    "check_D_level",
    "confidence",
    "z_confidence",
    "flip_px",
    "flip_rel",
    "z_flip",
    "flag_E_confidence",
    "flag_E_flip",
    "check_E_level",
    "check_E_flip_level",
    *FLAGS.values(),
    "checks_fired",
    "n_checks",
    "flag_any",
    "flag_level",
    "missing_scale",
    "qc_unavailable",
    "needs_review",
    "accepted_wl_mm",
]


# -------------------------------------------------------------------- I/O


def read_meta(path, names):
    """
    Optional metadata CSV -> image, genus, px_per_mm for every name.
    Columns: image (required), genus or species, px_per_mm (optional).
    Image names match with or without extension.
    """
    out = pd.DataFrame({"image": list(names)})
    out["genus"] = None
    out["px_per_mm"] = np.nan
    if path is None:
        return out
    meta = pd.read_csv(path)
    if "image" not in meta:
        raise ValueError("metadata CSV needs an 'image' column")
    if "genus" not in meta:
        meta["genus"] = (
            meta["species"].map(lambda s: genus_of(s) if isinstance(s, str) else None)
            if "species" in meta
            else None
        )
    meta["genus"] = meta["genus"].map(normalize_genus)
    if "px_per_mm" not in meta:
        meta["px_per_mm"] = np.nan
    if "check" in meta:
        accepted = meta["check"].astype("string").str.strip().str.lower().eq("false")
        meta["px_per_mm"] = meta["px_per_mm"].where(accepted.fillna(False))
    meta["key"] = meta["image"].map(image_key)
    if meta["key"].duplicated().any():
        raise ValueError("metadata CSV has duplicated images")
    out["key"] = out["image"].map(image_key)
    out = out.drop(columns=["genus", "px_per_mm"]).merge(
        meta[["key", "genus", "px_per_mm"]], on="key", how="left"
    )
    out["px_per_mm"] = pd.to_numeric(out["px_per_mm"], errors="coerce")
    out.loc[~(np.isfinite(out.px_per_mm) & out.px_per_mm.gt(0)), "px_per_mm"] = np.nan
    out["genus"] = out["genus"].astype(object).where(out["genus"].notna(), None)
    return out.drop(columns="key")


def normalize_genus(genus):
    """' camponotus ' -> 'Camponotus'; missing or blank -> None."""
    if not isinstance(genus, str) or not genus.strip():
        return None
    genus = genus.strip()
    return genus[0].upper() + genus[1:].lower()


def read_name_list(path):
    """Image names from a CSV with an 'image' column (other columns ignored)."""
    names = pd.read_csv(path)
    if "image" not in names:
        raise ValueError(f"{path} needs an 'image' column")
    return names["image"].astype(str).tolist()


def root_path(path):
    """A relative path is relative to the repository root; None stays None."""
    if path is None:
        return None
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def model_pool(mor_dig, annotated, images_dir, exclude=()):
    """
    Candidate images for the D/E model reference: mor_dig images the CV
    models never trained on (not annotated), not in `exclude`, on disk.
    """
    skip = {image_key(n) for n in annotated["image"]} | {image_key(n) for n in exclude}
    names = [f"{image_key(n)}.jpg" for n in mor_dig["image"]]
    return [n for n in names if image_key(n) not in skip and (images_dir / n).exists()]


def list_images(images_dir, csv_path=None):
    """
    Image files of the folder; with a CSV, only its images (matched with or
    without extension), plus the CSV names not found.
    """
    files = sorted(
        p.name for p in Path(images_dir).iterdir() if p.suffix.lower() in IMAGE_EXT
    )
    if csv_path is None:
        return files, []
    by_key = {image_key(f): f for f in files}
    if len(by_key) != len(files):
        raise ValueError("Image filenames must have unique stems")
    found, missing = [], []
    for name in pd.read_csv(csv_path)["image"].astype(str):
        if image_key(name) in by_key:
            found.append(by_key[image_key(name)])
        else:
            missing.append(name)
    return found, missing


def resolve_device(device):
    import torch

    if device != "auto":
        return device
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def trained_with_flip(run_dirs):
    """True if every run's training data used a random horizontal flip."""
    from omegaconf import OmegaConf

    def flip_p(run_dir):
        cfg = OmegaConf.load(run_dir / "config.yaml")
        jt = cfg.datasets.train.get("joint_transform") or {}
        return float(jt.get("flip_p", 0) or 0)

    return all(flip_p(d) > 0 for d in run_dirs)


def run_dirs_of(runs):
    single = ROOT / "saved" / runs
    if (single / "model_best.pth").is_file():
        return [single]
    dirs = sorted((ROOT / "saved").glob(f"{runs}_f[0-9]*"))
    if not dirs:
        raise FileNotFoundError(f"no saved/{runs} checkpoint or saved/{runs}_f<k> runs")
    return dirs


# ------------------------------------------------------------- commands


def cmd_build_references(args):
    ref_dir = ROOT / args.ref_dir
    ref_dir.mkdir(parents=True, exist_ok=True)
    mor_dig = pd.read_csv(ROOT / args.mor_dig)
    images_dir = root_path(args.images_dir)
    annotated = annotated_table(ROOT / args.annotations, images_dir, mor_dig)
    print(f"mor_dig: {len(mor_dig)} rows | annotated images: {len(annotated)}")
    exclude = read_name_list(root_path(args.exclude_list)) if args.exclude_list else []
    if exclude:
        print(
            f"excluded from every reference: {len(exclude)} images ({args.exclude_list})"
        )

    body_path = ref_dir / BODY_FILE
    body = pd.DataFrame(
        {
            "image": annotated["image"],
            "body_mask_px": body_lengths(
                annotated["image"], images_dir, ROOT / args.masks_dir, mask_only=True
            )["body_px"].to_numpy(),
            "body_bbox_px": body_lengths(
                annotated["image"], images_dir, None, use_masks=False
            )["body_px"].to_numpy(),
        }
    )
    body.to_csv(body_path, index=False)
    r = body["body_bbox_px"] / body["body_mask_px"]
    print(
        f"body length: mask {body['body_mask_px'].notna().sum()}, foreground "
        f"{body['body_bbox_px'].notna().sum()} / {len(body)}; foreground / mask "
        f"median {r.median():.2f}, IQR {r.quantile(0.25):.2f}-{r.quantile(0.75):.2f}"
    )

    refs = build_data_references(mor_dig, annotated, body, exclude=exclude)
    refs.to_csv(ref_dir / DATA_REF_FILE, index=False)
    print(f"Saved {(ref_dir / DATA_REF_FILE).relative_to(ROOT)} ({len(refs)} rows)")
    summary = refs.assign(ok=refs["n"] >= args.min_genus_size)
    print(
        summary[summary["level"] == "genus"]
        .groupby("quantity")["ok"]
        .agg(["size", "sum"])
        .rename(
            columns={"size": "genera", "sum": f"genera with n >= {args.min_genus_size}"}
        )
        .to_string()
    )

    if args.runs:
        pool = model_pool(mor_dig, annotated, images_dir, exclude)
        rng = np.random.default_rng(args.seed)
        names = sorted(
            rng.choice(pool, min(args.n_model_images, len(pool)), replace=False)
        )
        device = resolve_device(args.device)
        print(
            f"model reference: {len(names)} unannotated images, {args.runs} on {device}"
        )
        run_dirs = run_dirs_of(args.runs)
        preds = predict_images(
            [images_dir / n for n in names],
            run_dirs,
            device,
            args.batch_size,
            flip=trained_with_flip(run_dirs),
        )
        model_refs = build_model_references(preds, preds["sizes"])
        out = ref_dir / f"model_{args.runs}.csv"
        model_refs.to_csv(out, index=False)
        pd.Series(names, name="image").to_csv(
            ref_dir / f"model_{args.runs}_images.csv", index=False
        )
        print(model_refs[["quantity", "n", "median", "mad"]].to_string(index=False))
        print(f"Saved {out.relative_to(ROOT)}")


def load_references(ref_dir, runs, *, require_model=True):
    ref_dir = ROOT / ref_dir
    path = ref_dir / DATA_REF_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing: run notebook 10 for the final references"
        )
    refs = pd.read_csv(path, keep_default_na=False, na_values=[""])
    refs["genus"] = refs["genus"].fillna("")
    model_path = ref_dir / f"model_{runs}.csv"
    if require_model and not model_path.is_file():
        raise FileNotFoundError(
            f"Missing frozen QC reference {model_path}. Run notebook 10 for the "
            "selected checkpoint or build references for the requested run."
        )
    model_refs = pd.read_csv(model_path) if model_path.is_file() else None
    if model_refs is not None:
        model_refs["genus"] = ""
    return refs, model_refs


def summarize(df):
    lines = [f"{len(df)} images | models per image: {df['n_models'].iloc[0]}"]
    for key in FLAGS:
        level_col = f"check_{key}_level"
        lv = df[level_col].value_counts().to_dict()
        lines.append(
            f"check {key}: {int(df[FLAGS[key]].sum())} flagged | reference level {lv}"
        )
    lines.append(f"body_source: {df['body_source'].value_counts().to_dict()}")
    levels = df["flag_level"].value_counts()
    lines.append(
        "flagged: high {} + review {} | scale_error (reported separately) {} | "
        "ok {}".format(
            *(int(levels.get(k, 0)) for k in ("high", "review", "scale_error", "ok"))
        )
    )
    return "\n".join(lines)


def cmd_flag(args):
    images_dir = root_path(args.images_dir)
    csv_path = root_path(args.csv)
    names, missing = list_images(images_dir, csv_path)
    if missing:
        print(f"WARNING: {len(missing)} CSV images not in the folder: {missing[:10]}")
    if args.limit:
        names = names[: args.limit]
    if not names:
        raise SystemExit("no images to flag")
    device = resolve_device(args.device)
    print(f"{len(names)} images, models {args.runs} on {device}")
    run_dirs = run_dirs_of(args.runs)
    trained_flip = trained_with_flip(run_dirs)
    flip = trained_flip and not args.no_flip
    if not flip:
        print("flip consistency (E) off: models not trained with flips, or --no-flip")
    preds = predict_images(
        [images_dir / n for n in names], run_dirs, device, args.batch_size, flip=flip
    )
    heatmap = preds["confidence"] is not None
    refs, model_refs = load_references(
        args.ref_dir, args.runs, require_model=heatmap or len(run_dirs) > 1
    )
    pred = prediction_table(names, preds)
    meta = read_meta(csv_path, names)
    masks_dir = None if args.no_masks else ROOT / args.masks_dir
    # Notebook 10 freezes mask statistics only. A foreground estimate needs
    # its own distribution and cannot be compared with mask extents.
    has_bbox = (refs.quantity.eq("wl_body_bbox") & refs.n.ge(args.min_genus_size)).any()
    body = body_lengths(
        names,
        images_dir,
        masks_dir,
        use_masks=not args.no_masks,
        mask_only=not has_bbox,
    )
    df = flag_table(
        pred, meta, body, refs, model_refs, args, heatmap=heatmap, flip=trained_flip
    )
    df = review_decisions(df, heatmap=heatmap, flip=trained_flip)

    out_dir = ROOT / "outputs" / "analysis" / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    folds = [c for c in df.columns if re.match(r"fold\d+_", c)]
    df[[c for c in OUTPUT_COLUMNS if c in df] + folds].to_csv(
        out_dir / "flags.csv", index=False
    )
    print(summarize(df))
    print(f"Manual review including missing inputs: {df.needs_review.sum()}/{len(df)}")
    print(f"Saved {(out_dir / 'flags.csv').relative_to(ROOT)}")


def add_threshold_args(parser):
    parser.add_argument("--z-threshold", type=float, default=3.5)
    parser.add_argument("--min-genus-size", type=int, default=5)
    parser.add_argument("--mad-floor", type=float, default=0.02)
    parser.add_argument("--scale-ratio-high", type=float, default=5.0)
    parser.add_argument("--scale-ratio-low", type=float, default=0.3)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build-references", help="reference tables, once")
    b.add_argument(
        "--runs",
        default="cv_heatmap_s1",
        help="also build the D/E model reference for these CV runs ('' to skip)",
    )
    b.add_argument("--n-model-images", type=int, default=500)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument(
        "--exclude-list",
        default=None,
        help="CSV with an 'image' column: images left out of every reference",
    )

    f = sub.add_parser("flag", help="flag a folder of images")
    f.add_argument("--images-dir", required=True)
    f.add_argument("--csv", default=None, help="image, genus or species, px_per_mm")
    f.add_argument("--runs", default="cv_heatmap_s1")
    f.add_argument("--out-name", default="new_images_flags")
    f.add_argument(
        "--no-masks", action="store_true", help="always use the foreground box"
    )
    f.add_argument("--no-flip", action="store_true", help="skip the mirrored pass")
    f.add_argument("--limit", type=int, default=0)
    add_threshold_args(f)

    b.add_argument("--images-dir", default="data/images/original")
    b.add_argument(
        "--min-genus-size", type=int, default=5, help="only used in the printed summary"
    )
    for p in (b, f):
        p.add_argument("--ref-dir", default=str(REF_DIR))
        p.add_argument("--mor-dig", default="data/mor_dig.csv")
        p.add_argument("--annotations", default="data/WL_digitalized.csv")
        p.add_argument("--masks-dir", default="data/images/mask")
        p.add_argument("--device", default="auto")
        p.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args(argv)


if __name__ == "__main__":
    a = parse_args()
    cmd_build_references(a) if a.command == "build-references" else cmd_flag(a)
