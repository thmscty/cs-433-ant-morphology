"""Scale extraction: YOLO box -> geometric refinement -> PaddleOCR legend.

Given a specimen photograph, YOLO finds the scale bar, a morphological refinement measures its
length in pixels, PaddleOCR reads the legend (e.g. "0.5 mm") and px_per_mm = length / legend value.
Images whose legend cannot be read, or has a value never seen in the training split, are flagged
(check = True) and get no px_per_mm.

See notebooks/02_extract_scale_yolo.ipynb (section 4) for the geometry checks.
"""

import re

import cv2
import numpy as np
from PIL import Image

# Detector
CONF = (
    0.25  # YOLO confidence threshold (library default; the most confident box is used)
)

# Geometric refinement
BOX_MARGIN = 15  # px of context added around the YOLO box for the working crop
BOX_PAD = 10  # padding used when the YOLO labels were made (bar = box shrunk by this)
BOX_TOL = 6  # px of tolerance for YOLO box imprecision (measured on validation)
PAD_Y_REL = 0.04  # vertical context around the box (fraction of image height)
MAX_THICK_REL = 0.03  # thickest bar (fraction of image height)
MIN_CONTRAST = 20  # gray levels: minimum bar/background contrast
OPEN_REL = 0.15  # horizontal opening kernel (fraction of box width)
ROW_TOL = 4  # px: segments on the same row are merged into one bar

# Legend reading
LEGEND_PAD_X = 0.60  # legend crop margin on each side (fraction of the bar length)
LEGEND_MIN_PAD_X = 0.08  # legend crop minimum margin (fraction of image width)
LEGEND_PAD_Y = 0.10  # legend crop half-height (fraction of image height)
UPSCALE = 2  # OCR crop enlargement

COLUMNS = ["image", "len_px", "legend_raw", "scale_mm", "check", "px_per_mm", "source"]


def source_of(name):
    """Source collection of an image: the leading letters of its file name."""
    prefix = re.match(r"[a-z]+", name.lower())
    return prefix.group() if prefix else "unknown"


def legend_rules(train):
    """Allowed millimetre values by source, with a pooled fallback for unseen sources."""
    return train.groupby(train.image.map(source_of)).scale.agg(set).to_dict(), set(
        train.scale
    )


def detect_box(model, image, imgsz=1024):
    """Most confident scale-bar box as ((x1, y1, x2, y2), conf), or (None, nan)."""
    boxes = model.predict(image, imgsz=imgsz, conf=CONF, verbose=False)[0].boxes
    if len(boxes) == 0:
        return None, np.nan
    i = int(boxes.conf.argmax())
    return boxes.xyxy[i].tolist(), float(boxes.conf[i])


def refine_bar(image, box):
    """Measure the horizontal bar inside a YOLO box. Returns dict(x1, x2, y, len_px) or None."""
    gray = np.array(image.convert("L"))
    H, W = gray.shape
    bx1, by1, bx2, by2 = box
    pad_y = int(PAD_Y_REL * H)
    x0, x1 = max(0, int(bx1) - BOX_MARGIN), min(W, int(bx2) + BOX_MARGIN)
    y0, y1 = max(0, int(by1) - pad_y), min(H, int(by2) + pad_y)
    crop = gray[y0:y1, x0:x1]
    # The bar must lie inside the YOLO box: labels were the bar plus BOX_PAD px per side,
    # except where the box touches the image border (no padding there).
    left_lim = bx1 if bx1 <= 2 else bx1 + BOX_PAD - BOX_TOL
    right_lim = bx2 if bx2 >= W - 2 else bx2 - BOX_PAD + BOX_TOL
    if (
        right_lim - left_lim < 3
    ):  # degenerate (very small box): fall back to the box itself
        left_lim, right_lim = bx1, bx2
    tall = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, int(2 * MAX_THICK_REL * H) | 1)
    )
    wide = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(9, int(OPEN_REL * (bx2 - bx1))), 1)
    )
    best, best_score = None, 0.0
    for op in (cv2.MORPH_BLACKHAT, cv2.MORPH_TOPHAT):  # dark bar, light bar
        # black-hat keeps thin dark structures, top-hat thin light ones: local contrast with
        # the vertical surroundings, independent of the absolute gray level
        contrast = cv2.morphologyEx(crop, op, tall)
        mask = (contrast > MIN_CONTRAST).astype(np.uint8) * 255
        mask[:, : max(0, int(left_lim) - x0)] = 0  # nothing outside the box limits
        mask[:, max(0, int(right_lim) - x0) :] = 0
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, wide
        )  # keep only long horizontal runs
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        parts = []
        for (x, y, w, h, _), (_, cy) in zip(
            stats[1:], centers[1:]
        ):  # row 0 is the background
            inside = by1 - 5 <= cy + y0 <= by2 + 5
            if inside and h <= MAX_THICK_REL * H + 2:
                score = (
                    w * contrast[y : y + h, x : x + w].mean()
                )  # length x mean contrast
                parts.append((score, x, x + w, cy))
        if not parts:
            continue
        main = max(parts)
        row = [
            q for q in parts if abs(q[3] - main[3]) <= ROW_TOL
        ]  # rejoin a bar split by a leg
        score = sum(q[0] for q in row)
        if score > best_score:
            left, right = min(q[1] for q in row), max(q[2] for q in row)
            best_score = score
            best = {
                "x1": int(left + x0),
                "x2": int(right + x0),
                "y": float(main[3] + y0),
                "len_px": int(right - left),
            }
    return best


def legend_crop(image, bar, pad_x_rel=LEGEND_PAD_X, pad_y_rel=LEGEND_PAD_Y):
    """Crop around the bar (the legend is just above or below it).

    Returns the crop and the (left, top) corner of the crop in image coordinates.
    """
    W, H = image.size
    pad_x = max(pad_x_rel * bar["len_px"], LEGEND_MIN_PAD_X * W)
    left, top = max(0, int(bar["x1"] - pad_x)), max(0, int(bar["y"] - pad_y_rel * H))
    right, bottom = min(W, int(bar["x2"] + pad_x)), min(
        H, int(bar["y"] + pad_y_rel * H)
    )
    return image.crop((left, top, right, bottom)), (left, top)


def load_ocr():
    from paddleocr import PaddleOCR

    return PaddleOCR(
        lang="en",
        engine="onnxruntime",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )


def ocr_lines(ocr, image, bar, pad_x_rel=LEGEND_PAD_X, pad_y_rel=LEGEND_PAD_Y):
    """Text lines read around the bar.

    Each line is a dict with its text, its bounding box (x0, x1, y0, y1) and centre y in image
    coordinates, and `offset`: the distance (px) of the line from the centre of the crop.
    """
    crop, (left, top) = legend_crop(image.convert("RGB"), bar, pad_x_rel, pad_y_rel)
    big = crop.resize((crop.width * UPSCALE, crop.height * UPSCALE), Image.LANCZOS)
    result = ocr.predict(np.array(big)[:, :, ::-1].copy())[0]  # PaddleOCR expects BGR
    boxes = []
    for text, poly in zip(result["rec_texts"], result["rec_polys"]):
        pts = np.asarray(poly, dtype=float)  # 4 corners of the text box (x, y)
        boxes.append(
            {
                "yc": pts[:, 1].mean(),
                "x0": pts[:, 0].min(),
                "x1": pts[:, 0].max(),
                "y0": pts[:, 1].min(),
                "y1": pts[:, 1].max(),
                "h": np.ptp(pts[:, 1]),
                "text": text,
            }
        )
    boxes.sort(key=lambda b: (b["yc"], b["x0"], b["h"], b["text"]))
    groups = []
    for box in boxes:  # group boxes such as "1" and "mm" into one line
        if groups and abs(box["yc"] - groups[-1][-1]["yc"]) < 0.5 * max(box["h"], 1):
            groups[-1].append(box)
        else:
            groups.append([box])
    lines = []
    for group in groups:
        yc = np.mean([b["yc"] for b in group])
        lines.append(
            {
                "text": " ".join(
                    b["text"] for b in sorted(group, key=lambda b: b["x0"])
                ),
                "x0": left + min(b["x0"] for b in group) / UPSCALE,
                "x1": left + max(b["x1"] for b in group) / UPSCALE,
                "y0": top + min(b["y0"] for b in group) / UPSCALE,
                "y1": top + max(b["y1"] for b in group) / UPSCALE,
                "y": top + yc / UPSCALE,
                "offset": abs(yc - big.height / 2) / UPSCALE,
            }
        )
    return lines


def read_legend(ocr, image, bar):
    """Text of the 'mm' line closest to the bar (or all the text if no line has 'mm')."""
    lines = ocr_lines(ocr, image, bar)
    with_unit = [line for line in lines if "mm" in line["text"].lower()]
    if with_unit:
        return min(with_unit, key=lambda line: line["offset"])["text"]
    return " ".join(line["text"] for line in lines)


def parse_mm(text):
    """Legend value in mm, or NaN. Clipped or ambiguous readings give NaN."""
    text = (
        str(text).replace(",", ".").replace(":", ".")
    )  # ':' is a common misread decimal point
    micron = re.search(r"(?<![\d.])(\d+)\s*[\u00b5\u03bcu]m\b", text, re.IGNORECASE)
    if micron:  # legend in micrometres, e.g. "500 um" -> 0.5 mm
        return float(micron.group(1)) / 1000
    match = re.search(r"([0-9lI|Oo][0-9lI|Oo. ]*?)\s*mm", text, re.IGNORECASE)
    if not match:
        return np.nan
    before = text[: match.start()]
    if (
        before and not before[-1].isspace()
    ):  # e.g. ").2 mm": the leading digit is damaged
        return np.nan
    number = match.group(1).translate(str.maketrans("lI|Oo", "11100")).strip()
    if re.fullmatch(r"0[ .]+\d+", number):
        number = "0." + number[1:].lstrip(" .")
    elif re.fullmatch(r"0\d+", number):
        number = "0." + number[1:]
    try:
        return float(number)
    except ValueError:
        return np.nan


def extract(path, model, ocr):
    """Run detection, refinement and OCR on one image."""
    with Image.open(path) as raw:
        image = raw.convert("RGB")
    row = {"image": path.name, "len_px": np.nan, "legend_raw": "", "det_conf": np.nan}
    box, score = detect_box(model, image)
    bar = refine_bar(image, box) if box else None
    if bar:
        row.update(**bar, det_conf=score, legend_raw=read_legend(ocr, image, bar))
    return row


def finalize(raw, allowed_by_source, allowed_all):
    """Add scale_mm, px_per_mm, check and source (see COLUMNS).

    A legend value is accepted only if it appears in the training annotations of the same source
    (or in any source, for a source not seen in training).
    """
    if raw.image.isna().any() or raw.image.duplicated().any():
        raise ValueError("Expected one reading per image")
    df = raw.copy()
    df["source"] = df.image.map(source_of)
    df["scale_mm"] = df.legend_raw.fillna("").map(parse_mm)
    known = [
        mm in allowed_by_source.get(s, allowed_all)
        for s, mm in zip(df.source, df.scale_mm)
    ]
    valid = np.isfinite(df.len_px) & df.len_px.gt(0) & df.scale_mm.gt(0)
    df["check"] = ~(np.array(known, dtype=bool) & valid)
    df["px_per_mm"] = np.where(df.check, np.nan, df.len_px / df.scale_mm)
    return df[COLUMNS]
