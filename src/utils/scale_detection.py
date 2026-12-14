"""Historical band detector and EasyOCR parser for the previous export only."""

import re

import cv2
import numpy as np
from PIL import Image

# Where to look for the bar: (top, bottom) as fractions of the image height.
# Observed minimum of bar_y_rel (casent 0.827, antweb 0.610, anic 0.605) minus a margin of 0.05; antweb also has a top cluster.
BANDS = {
    "casent": [(0.78, 1.0)],
    "antweb": [(0.0, 0.10), (0.56, 1.0)],
    "anic": [(0.55, 1.0)],
}
DEFAULT_BANDS = [(0.0, 0.10), (0.55, 1.0)]  # blf, asusibr: too few images to know

# Limits on the bar, from the manual bars (sizes relative to the image)
MIN_BAR_REL = 0.04  # shortest manual bar: 0.053 of the width
MAX_BAR_REL = 0.70  # longest manual bar: 0.560 of the width
MAX_THICK_REL = 0.03  # thickest manual bar: 0.024 of the height (bar_profile)
MIN_ASPECT = 7  # lowest length/thickness: 9.5 (bar_profile)
MIN_CONTRAST = 20  # gray levels; lowest measured bar/background contrast: 27 (casent)


def detect_bar(im, source=None):
    """Find the scale bar of a PIL image.

    Returns a dict (x1, x2, y, len_px, score) in image coordinates, or None.
    score = mean contrast of the segment; the best has the highest len_px * score.
    """
    gray = np.array(im.convert("L"))
    H, W = gray.shape
    # vertical kernel with height > thickness of any bar (2*MAX_THICK_REL*H) => to measure contrast wrt the background
    tall = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, int(2 * MAX_THICK_REL * H) | 1)
    )
    # horizontal kernel with width > minimum bar length (MIN_BAR_REL*W) => to keep only long horizontal runs
    wide = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(1, int(MIN_BAR_REL * W)), 1)
    )  # >= 1 px on tiny images
    candidates = []  # list of dicts (x1, x2, y, len_px, score) for each candidate bar
    for op in (cv2.MORPH_BLACKHAT, cv2.MORPH_TOPHAT):  # dark bar, then light bar
        # black-hat = closing - image: the closing fills dark structures thinner than the kernel, so the difference
        # keeps thin dark lines. top-hat = image - opening: same for thin light lines.
        contrast = cv2.morphologyEx(
            gray, op, tall
        )  # vertical contrast wrt the background, for each pixel
        mask = (contrast > MIN_CONTRAST).astype(np.uint8) * 255
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, wide
        )  # keep only long horizontal segments
        for top, bottom in BANDS.get(source, DEFAULT_BANDS):
            top, bottom = int(top * H), int(bottom * H)
            if bottom <= top:
                continue  # empty band (image only a few px high)
            _, _, stats, _ = cv2.connectedComponentsWithStats(mask[top:bottom])
            for x, y, w, h, _ in stats[1:]:  # row 0 is the background
                if (
                    h <= MAX_THICK_REL * H
                    and w >= MIN_ASPECT * h
                    and w < MAX_BAR_REL * W
                ):
                    score = contrast[top + y : top + y + h, x : x + w].mean()
                    candidates.append(
                        {
                            "x1": int(x),
                            "x2": int(x + w),
                            "y": top + y + h / 2,
                            "len_px": int(w),
                            "score": float(score),
                        }
                    )
    return max(candidates, key=lambda c: c["len_px"] * c["score"], default=None)


LEGEND_PAD_Y = (
    0.10  # half-height of the crop around the bar, as a fraction of the image height
)
LEGEND_PAD_X = (
    0.10  # extra width on each side of the bar, as a fraction of the bar length
)
MICROMETRE = {
    "um",
    "\u00b5m",
    "\u03bcm",
}  # legend units read as micrometres (micro sign or Greek mu)
UPSCALE = 2  # small text reads better enlarged, but the OCR time grows with its square


def source_of(name):
    """Leading lowercase letters of the file name (casent, antweb, ...), or None: default bands."""
    m = re.match(r"[a-z]+", name)
    return m.group() if m else None


def legend_crop(im, bar):
    """Crop around the detected bar: the legend text is just above or below it."""
    W, H = im.size
    pad_x = LEGEND_PAD_X * bar["len_px"]
    x0, x1 = max(0, int(bar["x1"] - pad_x)), min(W, int(bar["x2"] + pad_x))
    y0, y1 = max(0, int(bar["y"] - LEGEND_PAD_Y * H)), min(
        H, int(bar["y"] + LEGEND_PAD_Y * H)
    )
    return im.crop((x0, y0, x1, y1))


def legend_text(im, bar, reader):
    """Raw OCR text of the legend around the detected bar."""
    crop = legend_crop(im.convert("L"), bar)  # gray: colour does not help the OCR
    img = np.array(
        crop.resize((crop.width * UPSCALE, crop.height * UPSCALE), Image.LANCZOS)
    )
    return " ".join(
        reader.readtext(img, detail=0)
    )  # returns string with text separated by spaces


def parse_mm(text):
    """Value (mm) in the legend text, or NaN. Digits are read as a string: a lost decimal point does not matter.
    Assumes legends up to 5 mm: "10" or "100" is read as 1 (the extra zeros are usually "mm" misread).
    Micrometre legends ("500 um", "200 µm") are converted to mm."""
    text = text.translate(
        str.maketrans("lI|VOoTZS", "111100125")
    )  # frequent OCR confusions
    # a number (digits with any run of separators: "0. 2") followed by units (even misread)
    m = re.search(
        r"((?:\d[\s.,]*)+)\s*([mrniuw\u00b5\u03bc]{2,3})\b", text, re.IGNORECASE
    )
    if not m:
        return np.nan  # NaN if no unit is found
    d = re.sub(r"\D", "", m.group(1))  # "0.5", "05", "0 5", "0. 2" -> "05", "02"
    if m.group(2).lower() in MICROMETRE:
        return (
            float(d) / 1000 if d[0] != "0" else np.nan
        )  # 500 um -> 0.5 mm; "05 um" is ambiguous
    if len(d) > 1 and d[0] == "0":
        return float(
            "0." + d[1:]
        )  # 05 -> 0.5, 02 -> 0.2 (if starts with 0, the first digit is the decimal part)
    if set(d[1:]) <= {"0"}:
        return float(d[0])  # 1, 1.0, 1.00 -> 1 ; 2, 200 -> 2
    return np.nan  # ambiguous (22, 12): flagged


def finalize(table, annotations):
    """Notebook 02's last step, without OCR: from bar length and legend text to scale_mm, check and px_per_mm.

    A parsed value is accepted only if the manual annotations of the same source use it
    (any annotated value for a source absent from the annotations). check=True means: verify by hand.
    """
    sources = annotations.image.map(source_of)
    valid = {s: set(g) for s, g in annotations.scale.groupby(sources)}
    every = set(annotations.scale)
    df = table.copy()
    df["scale_mm"] = df.legend_raw.fillna("").map(parse_mm)
    known = [
        mm in valid.get(source_of(n), every) for n, mm in zip(df.image, df.scale_mm)
    ]  # NaN is never known
    df["check"] = ~np.array(known, dtype=bool)
    df["px_per_mm"] = np.where(df.check, np.nan, df.len_px / df.scale_mm)
    df["source"] = df.image.map(source_of)
    return df
