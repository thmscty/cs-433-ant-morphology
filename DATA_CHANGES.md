# Data and calibration history

This document records the annotation releases, calibration updates and manual checks performed during the project.

## 1. Annotation releases

The laboratory provided 500 digitised photographs, to which we added 304 annotations. The expanded dataset contains 804 photographs and is available in [`data/WL_digitalized_new.csv`](data/WL_digitalized_new.csv) since commit `48c62c5`. For the original split, copy the team’s unmodified 500-row CSV to `data/WL_digitalized.csv` (see the [artifact manifest](ARTIFACTS.md)). The local copy is under `outputs/eda/inputs/`. Filtering the expanded release would retain revised clicks.

Six of the original photographs were digitised again for the expanded release. The nominal scale values remained unchanged.

| Photograph | Annotation update |
|---|---|
| `anic32-900057-1_p_1.jpg` | Revised clicks; original WL below 50 px |
| `antweb1008903_p_1.jpg` | Revised clicks; original WL below 50 px |
| `casent0005868_p_1.jpg` | Revised clicks; original WL below 50 px |
| `antweb1014002_p_1.jpg` | Revised clicks |
| `antweb1014007_p_1.jpg` | Revised clicks |
| `casent0004661_p_1.jpg` | Revised clicks |

The first three photographs were excluded from the original supervised experiments, leaving 497 usable annotations.

The expanded training, validation and test split (563/121/120) depends on the row order of all 804 annotations and random seed 42.

## 2. Calibration releases

Two automatic calibration exports are retained in the repository.

| File | Method | Accepted photographs |
|---|---|---:|
| [`data/scale_auto.csv`](data/scale_auto.csv) | YOLOv8n, geometric refinement and PaddleOCR | 3,505/3,542 (99.0%) |
| [`data/scale_auto_old.csv`](data/scale_auto_old.csv) | Previous EasyOCR-based method | 3,284/3,542 (92.7%) |

The current export originates from commit `bd1b7fc` and is used throughout the final pipeline. Its stored bar spans and OCR strings allow the acceptance decisions to be replayed using the vocabulary derived from the 563 training photographs. Detector bounding boxes are not included in the export.

The previous export is byte-identical to `dcbcc3b:data/scale_auto.csv` and is retained for historical comparisons. Its acceptance rules used the original 500 annotations, including photographs subsequently assigned to the expanded test set.

See notebook 02 for the extraction methodology, notebook 06 for the calibration comparison and the [README](README.md) for reproduction instructions.

## 3. Historical calibration corrections

### OCR parsing

Eight stored EasyOCR readings were corrected in commit `360c99f` following changes to `parse_mm` in commit `817b51e`.

The errors originated from decimal separators and incorrect handling of micrometre units. In all eight cases, the previously parsed legend value was ten times too large.

| Photograph | Bar (px) | OCR reading | Scale before (mm) | Scale after (mm) |
|---|---:|---|---:|---:|
| `casent0102150_p_1.jpg` | 176 | `0. 2 mm` | 2.0 | 0.2 |
| `casent0102556_p_1.jpg` | 176 | `0. 2 mm` | 2.0 | 0.2 |
| `ecofog-csg15-0307-02_p_1.jpg` | 233 | `500 um` | 5.0 | 0.5 |
| `ecofog-it14-0062-82_p_1.jpg` | 191 | `200 um` | 2.0 | 0.2 |
| `ecofog-it14-0123-11_p_1.jpg` | 291 | `500 um` | 5.0 | 0.5 |
| `ecofog-it14-0965-68_p_1.jpg` | 233 | `500 um` | 5.0 | 0.5 |
| `ecofog-mi15-0420-36_p_1.jpg` | 233 | `500 um` | 5.0 | 0.5 |
| `ecofog-pa14-0070-02_p_1.jpg` | 258 | `500 um` | 5.0 | 0.5 |

Only `scale_mm` and `px_per_mm` were updated. All eight photographs remained accepted.

### OCR crop failures

Four additional failures were caused by cropping the printed legend too tightly around the scale bar. The leading zero of `0.2 mm` was omitted, resulting in an incorrectly accepted value of 2 mm.

| Photograph | Previous OCR reading | Previous scale (mm) | Current decision |
|---|---|---:|---|
| `casent0054553_p_1.jpg` | `2 mr` | 2.0 | Accepted, 0.2 mm |
| `casent0235731_p_1.jpg` | `).2 mm` | 2.0 | Accepted, 0.2 mm |
| `casent0616726_p_1.jpg` | `).2 mn` | 2.0 | Accepted, 0.2 mm |
| `mcz-ent00524670_p_1.jpg` | `).2 mn` | 2.0 | Rejected |

The current extraction reads the correct legend value of 0.2 mm in all four cases. The last photograph is rejected because this value is absent from the training vocabulary for its source.

These examples illustrate the limitations of the previous OCR and cropping procedure.

## 4. Manual verification of catalogue discrepancies

Four photographs were manually inspected because their digitised Weber's length differed from the corresponding catalogue measurement by a factor greater than 1.5 in either direction.

The original photographs were examined with overlays of the WL endpoints and scale-bar annotations.

| Photograph | Species | Split | Digitised WL (mm) | Catalogue WL (mm) | Ratio |
|---|---|---|---:|---:|---:|
| `antweb1032151_p_1.jpg` | *Strumigenys anderseni* | Test | 0.459 | 0.82 | 0.56 |
| `casent0034340_p_1.jpg` | *Euponera maeva* | Train | 2.057 | 1.06 | 1.94 |
| `lacment323199_p_1.jpg` | *Temnothorax balnearius* | Train | 1.913 | 1.13 | 1.69 |
| `antweb1008064_p_1.jpg` | *Cataglyphis setipes* | Train | 3.626 | 2.35 | 1.54 |

The annotated landmarks and scale-bar clicks appeared consistent with the photographs. No annotations were changed as a result of this inspection.

The discrepancies may reflect differences in measurement procedures or specimen identity. The inspection of `lacment323199_p_1.jpg` also raised uncertainty about caste identification, which remains unconfirmed.

Catalogue measurements are therefore treated as an additional reference rather than error-free ground truth. A broader comparison between catalogue, manually digitised and automatically predicted measurements is presented in notebook 06.
