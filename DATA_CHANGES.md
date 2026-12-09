# Data changes on branch `review-fixes`

This branch, which starts from `7666d2b`, changes two data files. No annotation
coordinate or manual scale value was edited.

## 1. `data/WL_digitalized_new.csv`: new `original_500` column

Commit `7ea4744`.

- New boolean column `original_500`. It is `True` for the 500 images of the first
  digitization (`data/WL_digitalized.csv`, which is untracked) and `False` for the
  304 images added in the expanded release (500 True, 304 False).
- **Reason:** notebook 10 (cells 30 and 44) and `scripts/finalize_scale.py` needed the
  old CSV to tell the two groups apart. A fresh clone does not have that file.
- **Checks:**
  - All 500 old images are in the new file, and their `scale` values are identical.
  - The column was appended as text, so every existing byte, number format and CRLF
    line ending is unchanged. Loading the file with and without the column gives
    equal frames.
  - The seed-42 split is still 563 / 121 / 120.

## 2. `data/scale_auto.csv`: 8 rows re-parsed

Commit `7ea4744`, produced by `python scripts/finalize_scale.py`.

Only `scale_mm` and `px_per_mm` changed. The bar length (`len_px`) and the OCR text
(`legend_raw`) are the cached values from notebook 02, and no OCR was rerun. As in
notebook 02, a value is accepted only if it appears in the original 500 annotations
for the same source. All 8 rows were accepted before and are still accepted, so
3,284 of 3,542 scales are accepted, as before.

| Image | `len_px` | `legend_raw` | `scale_mm` before → after | `px_per_mm` before → after | Reason |
|---|---:|---|---|---|---|
| casent0102150_p_1.jpg | 176 | `0. 2 mm` | 2.0 → 0.2 | 88.0 → 880.0 | A |
| casent0102556_p_1.jpg | 176 | `0. 2 mm` | 2.0 → 0.2 | 88.0 → 880.0 | A |
| ecofog-csg15-0307-02_p_1.jpg | 233 | `500 um` | 5.0 → 0.5 | 46.6 → 466.0 | B |
| ecofog-it14-0062-82_p_1.jpg | 191 | `200 um` | 2.0 → 0.2 | 95.5 → 955.0 | B |
| ecofog-it14-0123-11_p_1.jpg | 291 | `500 um` | 5.0 → 0.5 | 58.2 → 582.0 | B |
| ecofog-it14-0965-68_p_1.jpg | 233 | `500 um` | 5.0 → 0.5 | 46.6 → 466.0 | B |
| ecofog-mi15-0420-36_p_1.jpg | 233 | `500 um` | 5.0 → 0.5 | 46.6 → 466.0 | B |
| ecofog-pa14-0070-02_p_1.jpg | 258 | `500 um` | 5.0 → 0.5 | 51.6 → 516.0 | B |

**Reasons** (parser fix in `src/utils/scale_detection.py`, commit `7971286`):

- **A.** `parse_mm` allowed only one separator between digits, so in `"0. 2 mm"` it
  matched only `"2 mm"` and returned 2 mm instead of 0.2 mm.
- **B.** `parse_mm` treated micrometre legends as millimetres, so `"500 um"` became
  5 mm. It now converts `um` and `µm` to mm (500 µm = 0.5 mm).

In all 8 rows the old value was 10× too large, which made any length in mm 10× too
large. `ecofog-csg15-0307-02` is in the expanded validation split. Its manual scale
is 0.5 mm, which confirms the new value.

### Known failure that remains (not changed)

On four photos, the printed legend "0.2 mm" is wider than its bar. The crop around
the bar cuts off the leading "0", so OCR reads `2 mr` or `).2 mm`, and the parsed
2 mm is still accepted. The parser cannot recover a digit the crop never contained.

| Image | Annotated | `legend_raw` | Accepted `scale_mm` | Printed |
|---|---|---|---:|---|
| casent0054553_p_1.jpg | yes (train; manual scale 0.2 mm) | `2 mr` | 2.0 | 0.2 mm |
| casent0235731_p_1.jpg | no | `).2 mm` | 2.0 | 0.2 mm |
| casent0616726_p_1.jpg | no | `).2 mn` | 2.0 | 0.2 mm |
| mcz-ent00524670_p_1.jpg | no | `).2 mn` | 2.0 | 0.2 mm |

Notebook 10 uses `casent0054553` (section 6) and `casent0235731` (section 8) as
examples. Widening the crop and rerunning OCR would fix these four.

## 3. WL rows checked against the photos (not changed)

These rows have a digitized WL that disagrees with the reference WL in
`data/mor_dig.csv` by more than 1.5×. Over all 804 rows, the median ratio is 0.99.
For each one, the scale clicks and WL clicks were drawn on the original photo.

| Image | Species | Split | Scale (mm) | Clicked bar (px) | Detected bar (px) | CSV WL (mm) | Reference WL (mm) | Ratio |
|---|---|---|---:|---:|---:|---:|---:|---:|
| antweb1032151_p_1.jpg | *Strumigenys anderseni* | test | 0.2 | 137.1 | 136 | 0.459 | 0.82 | 0.56 |
| casent0034340_p_1.jpg | *Euponera maeva* | train | 1.0 | 193.4 | 192 | 2.057 | 1.06 | 1.94 |
| lacment323199_p_1.jpg | *Temnothorax balnearius* | train | 0.5 | 142.0 | 147 | 1.913 | 1.13 | 1.69 |
| antweb1008064_p_1.jpg | *Cataglyphis setipes* | train | 2.0 | 266.1 | 288 | 3.626 | 2.35 | 1.54 |

In all four photos, the clicked scale matches the printed bar and the WL endpoints
sit on the anterior pronotum and the posterior propodeum.

| Image | Verdict |
|---|---|
| antweb1032151 | **The CSV value is right.** At the printed 0.2 mm scale, 0.82 mm would be longer than the whole mesosoma in the photo. |
| casent0034340 | **The CSV value is right for this photo.** The ratio is about 2, so the reference probably comes from a different specimen. |
| lacment323199 | **The CSV value matches the photo; less certain.** The head is not visible and the mesosoma looks like a queen's, so the reference (1.13 mm) may be for a worker. Confirm the caste before using this row. |
| antweb1008064 | **The CSV value is right for this photo.** *Cataglyphis* workers vary a lot in size, and the reference is probably from a smaller worker. |

None of these rows was edited. If `lacment323199` turns out to be a queen, think about
whether it belongs in a worker WL dataset.
