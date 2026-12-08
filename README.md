# Ant morphology — CS-433

A computer vision project exploring ant images and morphological measurements.

## Structure

```text
├── data/
│   ├── images/                     # Dataset images
│   └── metadata.csv                # Optional metadata template
├── notebooks/
│   └── 01_data_exploration.ipynb    # Dataset exploration
├── outputs/                        # Generated figures and results
├── requirements.txt
└── README.md
```

## Where to put the data

Copy images into **`data/images/`** and CSV files into **`data/`**.
Keep the dataset's original filenames and subfolders. The notebooks expect:

```text
data/
├── images/
│   ├── original/          # Original photographs
│   └── mask/              # Segmentation masks, if available
├── WL_digitalized.csv     # Weber's length annotations; requires an "image" column
├── scale_auto.csv         # Automatically extracted image scales (px/mm)
└── metadata.csv           # Optional metadata
```

Notebook 01 contains the original exploration. `notebooks/02_additional_exploration.ipynb` prepares for the first lab meeting: a data inventory, file matching, annotation coverage, a few examples, and questions for the lab.

The two notebooks run independently. Notebook 02 does not calculate new measurements, read the RData file, or export files. Existing results in `outputs/` come from earlier versions.

Images, dataset CSVs, and results are ignored by Git; only the `metadata.csv` template is tracked. Keep the original data unchanged and save generated results in `outputs/`.

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Open `notebooks/01_data_exploration.ipynb` in VS Code and select `.venv` as the Python kernel.

Start with this notebook. Add scripts or a `src/` folder when code needs to be reused.

## Training pipeline

The `src/` folder, `train.py` and `inference.py` come from
[pytorch_project_template](https://github.com/Blinorot/pytorch_project_template)
(the recommended template for CS-433). Configuration uses Hydra (`src/configs/`).

```text
├── train.py / inference.py      # Entry points
└── src/
    ├── configs/                  # Hydra YAML configs (baseline.yaml = main config)
    ├── datasets/                 # Dataset classes (return dicts)
    ├── model/  loss/  metrics/   # Network, loss, metrics
    ├── transforms/               # Augmentations
    ├── trainer/                  # Training/eval loop, checkpointing
    ├── logger/                   # WandB / Comet ML writers
    └── utils/
```

```bash
pip install -r requirements.txt
python train.py                         # runs the template's dummy example
python train.py -cn=baseline trainer.n_epochs=5   # Hydra overrides
```

Checkpoints are saved in `saved/` (ignored by Git).

### Option 2: Weber's length landmarks

```bash
python train.py -cn=ant_landmarks                    # train (checkpoints in saved/landmarks_resnet34/)
python train.py -cn=ant_landmarks trainer.n_epochs=2 # quick check
python inference.py -cn=inference_ant                # val/test predictions -> data/saved/ant_landmarks/<part>/predictions.csv
```

`AntLandmarkDataset` (`src/datasets/ant_landmarks.py`) reads `data/WL_digitalized.csv`, flips the R
Y axis (origin bottom-left in R), orders points left-to-right, drops 3 broken annotations
(WL < 50 px) and makes a fixed 70/15/15 split (348/75/74 images). Metrics are in mm using the
manually digitalized scale bar: `WL_MAE_mm`, `WL_MAPE`, `landmark_err_px`.

### Deeper landmark head and geometric augmentation

The new opt-in experiment keeps the pretrained ResNet34 backbone and adds a
256 → 128 → 4 regression head with LayerNorm, GELU and dropout (0.3).
Training uses the existing color jitter plus horizontal flips (probability 0.5)
and translations up to 5% of the input dimensions. Images and landmarks move
together; flipped points are reordered left-to-right. Translations that would
remove a landmark are rejected. These transforms preserve physical length,
so the existing pixel/mm metrics remain valid even for non-square originals.
Validation and test images receive only the existing resize and normalization.

```bash
# Combined experiment
python train.py -cn=ant_landmarks_augmented
# Deeper head alone (existing color jitter remains)
python train.py -cn=ant_landmarks_augmented datasets.train.joint_transform=null writer.run_name=landmarks_mlp
# Geometric augmentation alone
python train.py -cn=ant_landmarks_augmented model=landmark_resnet writer.run_name=landmarks_geometry
# Original baseline
python train.py -cn=ant_landmarks
# Evaluate the combined experiment
python inference.py -cn=inference_ant_augmented
```

Compare validation `WL_MAE_mm`, `WL_MAPE` and `landmark_err_px` across these runs
using the same split and training seed; reserve test results for the final
choice. Increased capacity is an experiment, not a guarantee of better accuracy.
The baseline config and its checkpoint format are unchanged. For ablation
inference, set the matching `model`, checkpoint path and output `save_path`.

Run the focused regression tests with:

```bash
python -m unittest discover -s tests -v
```

### Alternative backbone notebook

Open `notebooks/04_efficientnet_comparison.ipynb` for an EfficientNet-B0 experiment
and a paired validation comparison against ResNet34. Training and inference are
explicit toggles; the default notebook only checks the architecture and reads
available results. The experiment changes only the backbone, retaining the
baseline linear head, 384-pixel input, color jitter and training configuration.

```bash
python train.py -cn=ant_landmarks_efficientnet
python inference.py -cn=inference_ant_efficientnet
```

### Automatic image scales in baseline inference

Run the **root** `02_extract_scale.ipynb` (the notebook under `notebooks/` is an
early stub) to create `data/scale_auto.csv`. Its optional dependencies are in
`requirements-scale.txt`; install them after `requirements.txt`. Extraction runs
on original-resolution images and caches OCR results. It is not repeated during
training or inference.

Baseline and alternative landmark inference now read this export when present.
Existing `pred_wl_mm` and ground truth keep the manual scale, while additional
`auto_px_per_mm`, `auto_scale_status`, `pred_wl_mm_auto` and `abs_err_mm_auto`
columns report the combined landmark + scale-extraction pipeline. Missing,
flagged, non-finite and non-positive scales do not produce automatic mm values;
there is no manual fallback. A missing CSV produces an explicit notice and
unavailable automatic results. Set `inferencer.auto_scale_path=null` to disable
this additional evaluation, or set another CSV path to use a different export.

The inference summary includes automatic-scale coverage, accepted/evaluated
counts, MAE/MAPE, and manual-scale errors on the same evaluated subset. Section 6
of `notebooks/03_review_predictions.ipynb` also applies the export to existing
baseline predictions without retraining.

Using extracted scales for final pixel-to-mm conversion makes sense. Replacing
manual training targets with OCR-derived scales would introduce measurement
errors. Keep manual references for training and evaluate the automatic pipeline
separately. Current detector rules were tuned on all annotated images, including
the later validation/test split: its scores are exploratory until rules are
frozen using training data only. Accepted OCR can still have an incorrect bar
length, so report coverage and inspect large errors.

### Outlier flagging of landmark predictions

`scripts/flag_outliers.py` flags validation predictions whose error looks too
large, following the feedback "if a species is an outlier compared to the
others, we could remove it". It reads `outputs/analysis/<model>/val_errors.csv`
and only writes new files; no data are deleted. Genus = first word of the
`mor_dig.csv` species (each species appears once).

- **A, reference error:** `|pred_wl_mm - mor_dig.WL| / mor_dig.WL > 0.20`.
  The script first prints how closely `mor_dig.WL` matches `true_wl_mm`
  (median 2.4–3%). Images where they differ by more than 10%
  (`--ref-disagreement`) are skipped as `reference_disagreement` and counted
  separately: mor_dig is not a trustworthy reference for them.
- **B, length vs genus:** robust z (`0.6745 (x - median) / MAD`) of predicted
  WL/TL against the ground-truth WL/TL of all 3542 `mor_dig` rows of the genus.
  The check flags `|z_pred| > 3.5` only when `|z_true| <= 3.5`, so a genuinely
  unusual ant does not count as a model error. WL/TL varies about 5% within a
  genus, compared with 23% for raw WL.
- **C, position vs genus:** robust z of the predicted WL segment angle and of its
  relative midpoint, against ground-truth landmarks of the genus
  (`load_annotations` in `src/datasets/ant_landmarks.py`, which applies the
  Y flip). If fewer than 50% of images belong to a large enough genus, the script
  uses a global reference and reports that. Like check B, an image is flagged
  only when some predicted feature has `|z| > 3.5` and no feature of the true
  segment does (`true_position_outlier` is False). An unusually framed photo
  therefore does not count as a model error.

Robust z uses `MAD = max(MAD, 0.02 * |median|)` (`--mad-floor`), so genera with
nearly identical reference values do not produce extreme z-scores. Genera with
fewer than 5 reference rows, or a floored MAD of 0, are `not_scored`.

```bash
python scripts/flag_outliers.py --model landmarks_resnet34_geomaug_s1
# -> outliers.csv (values, z-scores, checks_fired, flag_any) and outliers_examples.png
```

Out-of-fold predictions of the 5-fold CV runs (`saved/cv_resnet34_s1_f0..f4`) give
every train+val image (423) exactly one prediction from the fold model that held
it out. The fixed test part (74 images) is in no fold and is not predicted:

```bash
python scripts/predict_oof.py --runs cv_resnet34_s1 --out-name cv_resnet34_oof
python scripts/flag_outliers.py --model cv_resnet34_oof
```

Each fold's model is built from its run's `config.yaml` (any architecture), and
the fold split is rebuilt by `AntLandmarkDataset` from the same config and checked
against the fold size recorded in `info.log`. `--runs` selects the CV runs
(default `cv_resnet34_s1`), e.g. `--runs cv_heatmap_s1 --out-name cv_heatmap_oof`.

Cross-validation folds come from the dataset itself: set `n_folds` and `fold` on
the train and val datasets (`datasets.train.n_folds=5 datasets.val.n_folds=5
datasets.train.fold=K datasets.val.fold=K`). The folds are WL-stratified over the
fixed train+val pool (85/85/84/85/84 images); the fixed test part never enters a
fold. Runs saved before this change store the same folds as `cv_folds`/`cv_fold`.

#### Images without landmark annotations

`scripts/predict_unlabeled.py` predicts the 3042 `mor_dig.csv` images that are
not in `WL_digitalized.csv` with all five CV models. The prediction is the
coordinate-wise median of the fold points. `fold_spread_px` is the mean distance
from the fold points to that median, so it measures model disagreement. Lengths
are converted to mm with `data/scale_auto.csv`, but only for accepted, finite,
positive scales (`src/utils/auto_scale.py`). Other images get
`scale_status = no_scale` and no mm values.

```bash
python scripts/predict_unlabeled.py        # -> outputs/analysis/unlabeled_cv_ensemble/val_errors.csv
python scripts/flag_outliers.py --model unlabeled_cv_ensemble
python scripts/show_landmarks.py --model unlabeled_cv_ensemble --most-flagged 12 --grid

# same with the heatmap CV models
python scripts/predict_unlabeled.py --runs cv_heatmap_s1 --out-name unlabeled_cv_heatmap_ensemble
python scripts/flag_outliers.py --model unlabeled_cv_heatmap_ensemble
```

Without ground truth, `flag_outliers.py` handles the checks as follows:
- **A** compares the prediction with `mor_dig.WL` without the
  `reference_disagreement` guard. A flag can therefore come from a wrong
  mor_dig value or automatic scale.
- **B** works as before.
- **C** uses the annotated genus reference but skips the true-position rule.
- **D** flags robust z of `fold_spread_px` > 3.5, computed across all images.
- `no_scale` images skip A and B; C and D work in pixels.

The summary lists how many images each check scored, did not score, or skipped
for lack of a scale.

`flag_level` combines the checks:
- `scale_error`: predicted / mor_dig WL > 5 or < 0.3 (`--scale-ratio-high/-low`),
  and neither pixel-space check (C, D) fired. The landmarks look fine but the mm
  conversion does not. These images are also written to `scale_errors.csv`, with
  the OCR legend and the implied px/mm, for the scale-extraction step.
- `high`: 2 or more checks fired.
- `review`: exactly 1 check fired.
- `ok`: no check fired. `show_landmarks.py` draws only the prediction when `true_*`
is empty, adds fold points as small dots and shows `mor_dig.WL` in the title.

#### Images that are not in mor_dig.csv

`scripts/flag_new_images.py` flags predictions for images that have no
`mor_dig.csv` row. It does not use the image's own WL or TL. Each prediction is
compared with reference tables built once from `mor_dig.csv` and the WL
annotations. It uses the genus reference when the genus is known and has at
least 5 reference rows, and the global reference otherwise. Every check records
the level it used in `check_<X>_level`.

```bash
# 1. once: outputs/analysis/flag_references/ (references.csv, body_lengths.csv,
#    model_<runs>.csv for checks D and E, from 500 unannotated mor_dig images)
python scripts/flag_new_images.py build-references --runs cv_heatmap_s1

# 2. a folder of images, optionally with a CSV: image, genus or species, px_per_mm
python scripts/flag_new_images.py flag --images-dir path/to/images \
    --csv path/to/meta.csv --out-name new_batch   # -> outputs/analysis/new_batch/flags.csv
```

Relative paths are relative to the repository root. Genus names are normalized
(`" camponotus "` becomes `Camponotus`). `build-references --exclude-list
file.csv` (a CSV with an `image` column) leaves those images out of every
reference, including the pool of the model reference, so that images of
`mor_dig.csv` can be flagged as if they were new. The demo of notebook 09 does
this with `scripts/demo_images.txt`.

- **A′, WL vs genus range:** robust z of log(predicted WL in mm) against the
  mor_dig WL of the genus. It needs `px_per_mm`. A predicted WL more than 5 times,
  or less than 0.3 times, the genus median marks a `scale_error` candidate. An
  image whose genus is unknown, or has fewer than 5 rows, gets no candidate: the
  global WL range is too wide to tell a wrong scale from an unusual ant.
- **B′, WL / body length:** predicted WL px divided by body length px, against
  the same ratio on annotated images. Body length is the extent of the ant along
  its main axis. It comes from `data/images/mask/<name>.png` (head, mesosoma and
  gaster) when a mask exists. Otherwise it comes from a simple foreground
  segmentation: the oriented box of the largest blob. That box includes legs and
  the mount, so it has its own reference. The foreground segmentation fails on
  about 13% of the annotated images, which leaves B′ unscored for them.
- **C, position:** angle and midpoint of the predicted segment against the
  annotated segments of the genus, or of all annotated images otherwise. New
  images have no annotated segment to show that an unusual position is real. A
  position outlier therefore counts as C only when A′, B′, D or E also fires.
  Uncounted outliers are marked `c_alone`.
- **D, fold spread:** fold spread divided by the image diagonal, against the
  same models on unannotated reference images. If a run has no model
  reference, D uses the batch itself (at least 20 images).
- **E, heatmap models only:** low peak confidence (softmax probability of the
  heatmap peak), or a prediction that changes when the image is mirrored. The
  flip test runs only for models trained with horizontal flips
  (`cv_heatmap_aug_s1`). Models trained without flips fail on mirrored ants:
  their median flip distance is 8.8% of the diagonal for `cv_heatmap_s1`,
  against 0.6% for `cv_heatmap_aug_s1`.

`flag_level` works as in `flag_outliers.py`. `scale_error` needs the A′ ratio
out of range while the pixel checks are clean: no B′ flag (WL/body is in pixels,
so a wrong scale cannot trigger it), no position outlier (counted or not), and no
D or E flag. Summaries count it separately from `high` and
`review`.

**Validation** (`scripts/validate_flag_new_images.py`) runs the checks on the
423 annotated out-of-fold images as if they were new. Each fold is predicted by
the model that did not see it, and the references are rebuilt without that
fold. The genus and the annotated scale are passed as metadata. Check D needs
5 models per image, so it is not available here. The script compares the
result with `flag_outliers.py` on the same predictions. Results are in
`outputs/analysis/flag_new_validation_<oof>/summary.md`. "Flagged" means
`high` or `review`; `scale_error` was 0 for both pipelines on all three
models.

| CV runs | OOF WL MAE / MAPE | flagged: current / new (mask) | error > 10% flagged: current / new | error > 20% flagged: current / new | flagged with error < 5%: current / new | E fired (flip part) |
|---|---|---|---|---|---|---|
| `cv_heatmap_s1` | 0.0360 mm / 2.70% | 8 / 26 | 2 / 2 of 8 | none | 5 / 17 of 365 | 16 (off) |
| `cv_heatmap_aug_s1` | 0.0362 mm / 2.76% | 8 / 37 | 2 / 2 of 6 | none | 3 / 24 of 351 | 28 (4) |
| `cv_resnet34_s1` | 0.0714 mm / 5.23% | 9 / 10 | 7 / 3 of 55 | 4 / 0 of 6 | 1 / 4 of 249 | n/a |

The C rule above was added after the first validation. Without it, C fired
alone on 20–26 images per model, and the new pipeline flagged 52 heatmap
images (38 of them with error < 5%) and 30 ResNet-34 images.

`cv_heatmap_aug_s1` is the only run whose E includes flip consistency. E fires
on 28 images. Both of the run's flagged images with error > 10% come from E:
the 17.1% one through the flip test, the 11.0% one through low confidence. The 4
flip flags all have errors of 6.7–17.1%, while the OOF median error is about 2%.
The flip test is few but precise flags. Low confidence alone is noisier. Without the image's own mor_dig values,
the new pipeline still flags more good images than the current one. It also
misses the worst ResNet-34 failures. On those images the true WL / body
ratio is itself unusual for the genus, so a wrong prediction moves the ratio
toward the genus median rather than away from it. Read the flags of new images
as a list of images to review, not as an error detector as strong as
`flag_outliers.py` with mor_dig.

```bash
python scripts/validate_flag_new_images.py --oof cv_heatmap_oof --runs cv_heatmap_s1
python scripts/validate_flag_new_images.py --oof cv_resnet34_oof --runs cv_resnet34_s1
python scripts/validate_flag_new_images.py --oof cv_heatmap_aug_oof --runs cv_heatmap_aug_s1
```

### ResNet34 spatial heatmap experiment

The heatmap head predicts a 96 × 96 grid for each of the two Weber’s length
endpoints. Training uses spatial cross entropy with Gaussian targets centered
on the existing annotations (standard deviation 2 grid cells). Inference takes
the peak of each map and uses the existing pixel and millimetre conversions.
The experiment inherits the baseline split, ImageNet initialization, 384-pixel
input, color jitter, optimizer and validation checkpoint criterion.

From the project environment, train and evaluate on the validation split:

```bash
python train.py -cn=ant_landmarks_heatmap '~datasets.test'
python inference.py -cn=inference_ant_heatmap inferencer.trusted_checkpoint=true '~datasets.test'
```

The inference command loads the checkpoint you just trained. Predictions are
written to `data/saved/comparison_heatmap/val/predictions.csv`. The main tables and plots in
`notebooks/05_comparaison_simple.ipynb` include the heatmap head as the third
ResNet34 variant and compare the available models on the
same specimens using manual-scale WL MAE, WL MAPE and endpoint error.

### ResNet34 heatmap with geometric augmentation

This fourth ResNet34 run adds joint horizontal flips and translations to the
heatmap training pipeline. The model, heatmap loss and validation split match
the original heatmap experiment. Train from the project root and then export
the validation predictions using the checkpoint from that run:

```bash
python train.py -cn=ant_landmarks_heatmap_augmented '~datasets.test'
python inference.py -cn=inference_ant_heatmap_augmented inferencer.trusted_checkpoint=true '~datasets.test'
```

Open `notebooks/06_resnet34_comparison.ipynb` for the four-model comparison.

For the comparison including both EfficientNet-B0 variants and the mean-landmark
baseline, see `notebooks/07_all_models_comparison.ipynb`. It includes validation
rankings, paired model comparisons and each model's best and worst specimens.

### Heatmap model: 5-fold CV and final test

The heatmap model (`-cn=ant_landmarks_heatmap`) was cross-validated on the same
five folds and with the same settings as ResNet34 (seed 1, 40 epochs × 43
iterations, early stop 10); only the model and loss differ:

```bash
bash scripts/queues/cv_heatmap_s1.sh             # saved/cv_heatmap_s1_f0..f4, ~10 min per fold
python scripts/predict_oof.py --runs cv_heatmap_s1 --out-name cv_heatmap_oof
python scripts/flag_outliers.py --model cv_heatmap_oof
```

The held-out test part was then evaluated **once**, on the two models trained on
the fixed 70/15/15 split (`landmarks_resnet34_s1` and `landmarks_heatmap_s1`,
seed 1). The script refuses to overwrite existing results:

```bash
python train.py -cn=ant_landmarks_heatmap writer.run_name=landmarks_heatmap_s1 \
    trainer.seed=1 trainer.save_period=1000 '~datasets.test'
python scripts/evaluate_test.py   # -> outputs/analysis/test_final/
```

| | ResNet34 | Heatmap |
|---|---|---|
| 5-fold CV, OOF (423): WL MAE (mm) / MAPE / endpoint error (px) | 0.0714 / 5.23% / 27.4 | **0.0360 / 2.70% / 11.4** |
| Test (74): WL MAE (mm) / MAPE / endpoint error (px) | 0.0517 / 4.94% / 42.5 | **0.0400 / 3.91% / 19.4** |

On the test images, the paired heatmap − ResNet34 endpoint error is −23.1 px
(bootstrap 95% CI [−32.0, −12.2]). The WL MAE difference is −0.0117 mm, but its
CI [−0.0246, +0.0011] includes zero. Of the four clear ResNet34 failures, two are
fixed, Melophorus drops from 46% to 10% error and Aenictus remains wrong (19%
too short). `notebooks/08_outlier_detection.ipynb` (`MODEL = "cv_heatmap"`)
compares the flags of both models. The log of results is
`outputs/experiments.md`.

### Mean-landmark baseline

Run `python mean_landmark_baseline.py` to fit the four mean endpoint coordinates
on the unaugmented training split and export validation predictions to
`data/saved/mean_landmarks/val/predictions.csv`. The coordinates are fractions
of image width and height. Every specimen gets the same relative endpoints,
converted to millimetres using its original dimensions and manual scale.

## Final results on the expanded annotations (notebook 10)

`data/WL_digitalized_new.csv` holds the 804 usable digitizations: the original 500
(`original_500 = True`) plus 304 new specimens, with a few earlier clicks revised.
All final runs use it with the same seed-42 70/15/15 split (563 / 121 / 120).

`notebooks/10_final_results.ipynb` reads only files produced by one queue. Run it
first (several hours on a laptop; it skips recipes whose `saved/final804_*/TRAINED`
marker exists):

```bash
pip install -r requirements.txt -r requirements-scale.txt   # the notebook imports OpenCV
bash scripts/queues/final804.sh
```

The queue trains the seven CNN recipes without the test split (`'~datasets.test'`),
exports their validation predictions to `data/saved/final804_<recipe>/`, fits the
mean-landmark baseline (`data/saved/final804_mean/`) and times each checkpoint on
the CPU (`data/saved/final804_cpu_ms.csv`, with the machine's name). Then use
Restart & Run All on the notebook. It predicts the test split directly with the
selected and the linear models.

Section 5's "historical evidence" cell also reads the older exports listed in
`legacy_exports` (`data/saved/comparison_*`, `mean_landmarks`, `wl_weight_005`,
`baseline_review`), which come from the original 500-annotation runs above.

The automatic scales come from `data/scale_auto.csv` (notebook 02). After a change
to the legend parser in `src/utils/scale_detection.py`, refresh the export from its
cached OCR text without rerunning OCR:

```bash
python scripts/finalize_scale.py
```
