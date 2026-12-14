# Annotation and calibration history

## Current calibration

The YOLOv8n, geometric refinement and PaddleOCR workflow in notebook 02 produced
[`data/scale_auto.csv`](data/scale_auto.csv) at `bd1b7fc`. The recorded spans and
OCR strings allow us to replay the acceptance decisions using the 563 expanded
training images. The file has 3,542 rows, 3,505 accepted. It does not contain the
detector boxes. See the [README](README.md) for fresh extraction.

[`data/scale_auto_old.csv`](data/scale_auto_old.csv) is byte-identical to
`dcbcc3b:data/scale_auto.csv`. The EasyOCR corrections and photo checks below
describe that previous export. Its acceptance rules used the original 500,
including some images in the expanded test set.

## Annotation releases

The original 500 and the additional 304 are in [`data/WL_digitalized_new.csv`](data/WL_digitalized_new.csv)
since `48c62c5`. The earlier `data/WL_digitalized.csv` remains local.
The two releases have the same nominal scales on their 500 common photos.
Six have revised clicks (differences above 0.001 px). The first three below
previously had a WL segment shorter than 50 px.

- `anic32-900057-1_p_1.jpg`, `antweb1008903_p_1.jpg`, `casent0005868_p_1.jpg`
- `antweb1014002_p_1.jpg`, `antweb1014007_p_1.jpg`, `casent0004661_p_1.jpg`

Commit `360c99f` added the boolean `original_500` by matching image names.
This step preserved the annotations and row order. The 563/121/120 split
depends on that order and seed 42.

## Historical EasyOCR corrections

The previous version of `scripts/finalize_scale.py` reparsed eight stored
readings in `360c99f`. Only `scale_mm` and `px_per_mm` changed. All eight
remained accepted, leaving 3,284 of 3,542 accepted overall.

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

**Reasons** (parser fix in `src/utils/scale_detection.py`, commit `817b51e`):

- **A.** `parse_mm` allowed only one separator between digits, so in `"0. 2 mm"` it
  matched only `"2 mm"` and returned 2 mm instead of 0.2 mm.
- **B.** `parse_mm` treated micrometre legends as millimetres, so `"500 um"` became
  5 mm. It now converts `um` and `µm` to mm (500 µm = 0.5 mm).

In all 8 rows the old value was 10× too large, which made any length in mm 10× too
large. `ecofog-csg15-0307-02` is in the expanded validation split. Its manual scale
is 0.5 mm, which confirms the new value.

### Four historical crop failures

On four photos, the printed legend "0.2 mm" is wider than its bar. The old crop around
the bar cut off the leading "0", so OCR read `2 mr` or `).2 mm`, and the parsed
2 mm was accepted. The parser cannot recover a digit the crop never contained.

| Image | Annotated | `legend_raw` | Accepted `scale_mm` | Printed |
|---|---|---|---:|---|
| casent0054553_p_1.jpg | yes (train; manual scale 0.2 mm) | `2 mr` | 2.0 | 0.2 mm |
| casent0235731_p_1.jpg | no | `).2 mm` | 2.0 | 0.2 mm |
| casent0616726_p_1.jpg | no | `).2 mn` | 2.0 | 0.2 mm |
| mcz-ent00524670_p_1.jpg | no | `).2 mn` | 2.0 | 0.2 mm |

The current export reads 0.2 mm in all four cases. It accepts the three
`casent` photos and withholds `mcz-ent00524670` because the value was absent
from the training examples for this source.

## Historical photo checks

These rows have a digitized WL that disagrees with the reference WL in
`data/mor_dig.csv` by more than 1.5×. Over all 804 rows, the median ratio is 0.99.
For each one, the scale clicks and WL clicks were drawn on the original photo.

| Image | Species | Split | Scale (mm) | Clicked bar (px) | Previous detected bar (px) | CSV WL (mm) | Reference WL (mm) | Ratio |
|---|---|---|---:|---:|---:|---:|---:|---:|
| antweb1032151_p_1.jpg | *Strumigenys anderseni* | test | 0.2 | 137.1 | 136 | 0.459 | 0.82 | 0.56 |
| casent0034340_p_1.jpg | *Euponera maeva* | train | 1.0 | 193.4 | 192 | 2.057 | 1.06 | 1.94 |
| lacment323199_p_1.jpg | *Temnothorax balnearius* | train | 0.5 | 142.0 | 147 | 1.913 | 1.13 | 1.69 |
| antweb1008064_p_1.jpg | *Cataglyphis setipes* | train | 2.0 | 266.1 | 288 | 3.626 | 2.35 | 1.54 |

The original review found the clicks consistent with the photographs.
The catalogue and image measurements may describe different individuals.

None of these four annotations was changed. The review raised a caste
question for `lacment323199` because the head is obscured and the mesosoma
looked unusual. Caste and specimen identity remain unconfirmed.
