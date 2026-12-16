# Measuring Weber’s length from profile photographs

EPFL CS-433 · Ant morphology project in collaboration with the Bertelsmeier Group, Department of Ecology and Evolution (DEE), University of Lausanne (UNIL).

Start with [10 · Final results](notebooks/10_final_results.ipynb). The executed notebooks include the figures and tables. Section 8 shows a successful measurement, an unreadable legend, a flagged prediction and an error that passed every check. Section 9 compares the lab catalogue with the digitizations and predictions, then measures agreement before and after quality control across the collection.

Weber’s length (WL) spans the mesosoma from the anterior pronotum to the posterior propodeum. We predict these two points on an RGB image, restore their coordinates to the original resolution and divide the pixel distance by the estimated pixels per millimetre. YOLOv8n locates the scale bar, geometric refinement measures its width and PaddleOCR reads the legend. We use the supplied masks for a separate check on body proportions.

## What the laboratory would receive

| Expanded test set | Photos | WL MAE (mm) | WL MAPE |
|---|---:|---:|---:|
| Manual scale, all | 120 | 0.0333 | 2.53% |
| Manual scale, paired | 117 | 0.0331 | 2.54% |
| Automatic scale, paired | 117 | 0.0388 | 2.94% |
| Automatic, sent to review with a length | 11 | 0.0891 | 5.59% |
| Automatic, passed all checks | 106 | 0.0336 | 2.66% |

Of 120 photos, 3 lacked an accepted scale and 11 triggered quality control (QC). There was no overlap or additional missing check, leaving **14 for inspection and 106 automatic measurements (88.3%)**. The 95% bootstrap interval for MAE among passes was 0.0276–0.0403 mm. QC caught one of two calibrated errors above 10%. A short bar estimate escaped review even though it produced a 12.2% WL error.

The previous calibration gave 95 passes with 0.0312 mm MAE. On the 95 photos passing both pipelines, MAE rose to 0.0325 mm. The main gain was coverage. We used aligned masks, known genera and frozen statistics for the selected checkpoint. With genus withheld, pooled references gave 110 passes (0.0362 mm MAE) but missed both errors above 10% (notebook 09). The error cutoffs have no agreed biological tolerance attached.

## Experiments and files

| Notebook | Evidence |
|---|---|
| [01 · First meeting](notebooks/01_first_meeting.ipynb) | Image inventory, clicks, framing and 150 repeated digitizations |
| [02 · Scale extraction](notebooks/02_extract_scale_yolo.ipynb) | Detector labels, geometric refinement, legend parsing, coverage and calibration errors |
| [06 · ResNet-34](notebooks/06_resnet34_comparison.ipynb) | Four original heads or augmentation settings, training losses and shared specimens |
| [07 · All models](notebooks/07_all_models_comparison.ipynb) | Original seven-model comparison, size effects, paired changes and failure galleries |
| [09 · New images](notebooks/09_flag_new_images.ipynb) | Reference construction, individual checks and 35 unannotated examples |
| [10 · Final results](notebooks/10_final_results.ipynb) | Expanded study, EB-Net, validation grid, test comparisons, calibration, review workload and catalogue agreement |

`src/` contains datasets, transforms, models, losses, training, metrics and Hydra recipes. `scripts/results/` supports the final analysis. `scripts/` also contains inference, QC and historical cross-validation tools. `tests/` holds the regression tests. Earlier exploratory notebooks 03–05, the EasyOCR notebooks and the incomplete root scale file remain in Git at `bd1b7fc`. [Data history](DATA_CHANGES.md) records corrections to the annotations and earlier calibration.

The first release gave 497 usable photos (348/75/74) after excluding three segments shorter than 50 px. Six original photos were redigitized, including those three. The expanded release adds 304 photos. The seed-42 split of 563/121/120 requires the original order of all 804 image IDs and all corresponding photographs. The expanded loader stops if any are missing. Each refit has disjoint splits, but 64 expanded test photos appeared in the original experiments. We compared the initial heatmap with the linear model on test before running the validation grid. The results cannot establish performance on a new collection.

Validation selected an ImageNet ResNet-34 with geometry augmentation, 384 × 384 RGB input and two 96 × 96 heatmaps. The winning run used Gaussian σ = 1 cell, AdamW at 0.0003 with weight decay 0.0001, batch size 8, 70 updates per epoch and seed 1. Epoch 29 gave 0.0287 mm validation MAE. The trainer selected checkpoints by equally weighting batches, including the final one-photo batch. We kept those checkpoints and weighted photos equally in the comparisons. The earlier σ = 2 model had nearly identical test MAE. The stored Apple M2 timing of 86.61 ms/image is for that earlier model’s forward pass only.

## Reproduce the results

**To read the results**, open the executed notebooks in a notebook viewer. No downloads or Python environment are necessary beyond the repository. Start with 10. Its Section 9 reports paired catalogue comparisons and confidence intervals on 797 annotated and 117 test photographs.

### 1. Get the files

Clone the submitted revision of `submission/final` and run commands from its root. For the full replay, request the team's Drive folder. Assessor access has not been verified. The [artifact manifest](ARTIFACTS.md) gives paths, checksums and optional files.

1. Extract the lab images into `data/images/original/` (3,542 JPGs) and `data/images/mask/` (3,542 aligned PNGs). Keep the filenames, dimensions and modification times. Each mask uses the photo stem, one channel, zero background and positive ant labels.
2. From the Drive `saved/` folder copy **only** `model_best.pth` into each of the three existing run folders listed in the manifest. Leave the tracked configs, logs and validation exports in place. If Drive resets file dates, follow the [checkpoint timestamp instructions](ARTIFACTS.md#checkpoint-timestamps). Load only trusted checkpoints. The loaders read complete PyTorch objects.
3. For the original click audit and historical training, place the unmodified 500-row CSV in `data/WL_digitalized.csv`. Notebook 01 also looks in `outputs/eda/inputs/`. Keep the expanded annotation order unchanged.
4. For faster catalogue replay copy the two CSV/JSON cache pairs to `outputs/final/catalogue/`. Without a compatible cache, 10 runs the missing predictions and mask measurements on CPU.

### 2. Install the environment

For the **final analysis**, use the Python 3.14.7 environment below (macOS, PyTorch 2.15.0, torchvision 0.29.2, NumPy 2.3.5). Select this interpreter in VS Code or your Jupyter frontend. Restart the kernel and run all cells of each notebook separately.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python -m pip check
python scripts/finalize_scale.py
python -m unittest discover -s tests -v
```

For **landmark training** use the documented macOS setup (Python 3.9.6, PyTorch 2.8.0, torchvision 0.23.0, NumPy 1.26.4). Use this environment also for the optional live OCR pins. Create it separately. Replace `python3.9` with the path to the 3.9 interpreter if needed (here `/usr/bin/python3`). The analysis pins do not include the training logger. The two Torch versions cannot share the pixel cache.

```bash
python3.9 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

### 3. Choose the level of replay

| Task | Inputs beyond Git |
|---|---|
| Replay calibration with `python scripts/finalize_scale.py` | None. Rechecks the stored widths and OCR readings against the training vocabulary. Expect 3,505/3,542 accepted, including 797/804 annotated. |
| 01 · Inventory and repeats | Photos and masks. Overlays in `visualize/` or `vizualize/` under `data/images/` and original clicks are optional. |
| 02 · Scale replay | Annotated photos for splits and examples. Keep all `RUN_*` switches false. Curves and legend geometry are tracked. |
| 06 and 07 · Original validation | Original validation photos. The tracked exports, logs and unchanged validation clicks in the expanded CSV suffice. |
| 09 · QC | Photos, masks and the selected checkpoint. Rebuilds the reference tables in memory. |
| 10 · Final results | Photos, masks and all three checkpoints. Independent of 01–09. The catalogue caches are optional. Historical fold scores are quoted in 09. |

**Recalculate metrics without training.** Notebook 10 reads tracked validation endpoints, logs, CPU timings and the 18-run grid. It recomputes the mean baseline and applies the current calibration to validation predictions under `outputs/final/validation/`. The test and QC sections run inference. To recalculate just the catalogue tables from a supplied `measurements.csv`, use the analysis environment and run this from the root. This uses the saved QC decisions.

```bash
python - <<'PYCODE'
import pandas as pd
from scripts.results import catalogue as cat
data = pd.read_csv(cat.OUT / "measurements.csv", index_col="image")
pairs, intervals = cat.pairwise(data)
print(cat.matched_summary(pairs), intervals, cat.coverage(data), cat.catalogue_scores(data), sep="\n")
PYCODE
```

Section 9 matches `mor_dig.RData` to the CSV by specimen ID, species and measurements. The catalogue is an additional reference of uncertain independence. For the full rerun 10 checks cache hashes, inputs, image sizes and modification times, then recomputes calibration and QC. Move the cache pairs aside if replacing files while preserving size and timestamps. The main outputs are `outputs/final/{flags,previous_scale_flags,workload,performance,examples}.csv` and the tables and figures in `outputs/final/catalogue/`. Both flag files use the final rules.

**Run the selected checkpoint alone** on the expanded validation and test sets with the tracked scales. All 804 annotated photos are required to reconstruct the split.

```bash
python inference.py inferencer.trusted_checkpoint=true inferencer.device=cpu \
  dataloader.num_workers=0 dataloader.persistent_workers=false
```

This writes `data/saved/final_measurements/{val,test}/predictions.csv`. Here `pred_wl_mm` uses manual calibration and `pred_wl_mm_auto` uses automatic calibration.

### 4. New photographs and single-model QC

Each new photo needs its own scale. In the **Python 3.9** environment, replace the example paths with your folders. Use a fresh output directory for different OCR weights. The tracked detector is `saved/scale_yolov8n/weights/best.pt`. The English PaddleOCR models may download on first use. Their original versions are unconfirmed.

```bash
python -m pip install -r requirements-scale.txt
python scripts/extract_scale.py path/to/photos --out-dir outputs/new_scales
```

The command saves resumable raw readings and `calibration.csv`. Notebook 02 uses the same functions with `RUN_LIVE=True` for validation. Keep `RUN_TRAINING=False`. The optional `RUN_TEST`, `RUN_LEGEND_ANALYSIS` and `RUN_EXPORT` switches write fresh results and can replace local exports. Use a separate clone for these.

For QC use the **frozen** reference files distributed together or produced by 10. Supply aligned masks and unique stems. Only images in the CSV are scored. Add a `genus` or `species` column if known.

```bash
python scripts/flag_new_images.py flag --runs grid804_lr0.0003_s1_wd0.0001 \
  --images-dir path/to/photos --masks-dir path/to/masks \
  --csv outputs/new_scales/calibration.csv --ref-dir outputs/final \
  --device cpu --out-name new_batch
```

A checks WL plausibility, B checks WL relative to mask extent and C checks heatmap confidence and flip consistency. Unknown or small genera use pooled references for A and B. Missing masks leave B unavailable. Read `outputs/analysis/new_batch/flags.csv`. Here `pred_wl_mm` uses the supplied scale. Use `needs_review` to route missing scales, alarms and incomplete scores to a person. Only passes have an `accepted_wl_mm`.

## Optional retraining

Use a **separate fresh clone** of the submitted revision for training. Install the Python 3.9 environment there, activate it and copy the photographs. Leave the archived analysis clone and its outputs untouched. ImageNet initialisation may require a download. The following commands display the effective recipes without training.

```bash
python train.py --cfg job --resolve
python inference.py --cfg job --resolve
```

For one repeat, use an unused run name. The final recipe trains on 563 photographs and selects the checkpoint on 121 validation photographs. For a paired manual-scale test comparison, also copy the selected checkpoint into this clone. Run the evaluation only after training finishes.

```bash
python train.py writer.run_name=repeat804_heatmap_augmented
python scripts/evaluate_test.py --run-a grid804_lr0.0003_s1_wd0.0001 \
  --run-b repeat804_heatmap_augmented --device cpu --batch-size 8 --out-name repeat_vs_selected
```

The evaluator reloads both best checkpoints, predicts the same 120 photographs and writes per-image errors, summary and paired intervals under `outputs/analysis/repeat_vs_selected/`. Use a new output name for each repeat. A new model needs its own confidence and flip references for QC.

For the complete series, start in a fresh training clone **without downloaded landmark weights**. These queues replace run files, validation exports and timings in that clone. They fit nine models and 17 additional grid trials. The final command rebuilds `data/heatmap_grid.csv`.

```bash
PYTHON=python bash scripts/queues/final804.sh
PYTHON=python bash scripts/queues/heatmap_grid.sh
python -m scripts.results.tuning
```

A completed run needs both `TRAINED` and nonempty weights for reuse. The queues keep previous validation CSVs under `outputs/final804/` or `outputs/heatmap_grid/`. The trainer moves archived metadata without usable weights to `saved/.archive/<run>/`, refusing conflicting backups or unknown contents. Pending validation and checkpoints newer than the export block scoring. Preserve checkpoint timestamps when copying. If a transfer changes them, verify the hashes and restore the original timestamps or regenerate the validation exports in the separate clone.

For historical experiments restore the original annotations first. The `cv_*` queues, `predict_oof.py` and `validate_flag_new_images.py` concern the original split. Each held-out fold guided early stopping and checkpoint selection, so these are development estimates.

## Methods

We used [ResNet](https://arxiv.org/abs/1512.03385), [EfficientNet](https://proceedings.mlr.press/v97/tan19a.html) and [EB-Net](https://doi.org/10.1016/j.ecoinf.2020.101175) ([original implementation](https://github.com/linhlevandlu/CNN_Beetles_Landmarks)). The heatmap head follows the upsampling approach in [Simple Baselines](https://arxiv.org/abs/1804.06208) with our spatial cross-entropy objective. Other references include [AdamW](https://arxiv.org/abs/1711.05101), [YOLOv8](https://docs.ultralytics.com/models/yolov8/) and [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR). The training infrastructure was adapted from the [PyTorch project template](https://github.com/Blinorot/pytorch_project_template).

We used OpenAI Codex to help check the submission, correct documentation and notebook text, and test the reproduction workflows.
