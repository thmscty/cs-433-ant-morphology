# Measuring Weber’s length from profile photographs

EPFL CS-433 · Ant morphology project in collaboration with the Bertelsmeier Group, Department of Ecology and Evolution (DEE), University of Lausanne (UNIL).

Start with [10 · Final results](notebooks/10_final_results.ipynb). The executed notebooks include the figures and tables. The final four photographs show a successful measurement, an unreadable legend, a flagged prediction and an error that passed every check.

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
| [10 · Final results](notebooks/10_final_results.ipynb) | Expanded study, EB-Net, validation grid, test comparisons, calibration and review workload |

`src/` contains datasets, transforms, models, losses, training, metrics and Hydra recipes. `scripts/results/` supports the final analysis. `scripts/` also contains inference, QC and historical cross-validation tools. `tests/` holds the regression tests. Earlier exploratory notebooks 03–05, the EasyOCR notebooks and the incomplete root scale file remain in Git at `bd1b7fc`. [Data history](DATA_CHANGES.md) records corrections to the annotations and earlier calibration.

The first release gave 497 usable photos (348/75/74) after excluding three segments shorter than 50 px. Six original photos were redigitized, including those three. The expanded release adds 304 photos. The seed-42 split of 563/121/120 requires the original order of all 804 image IDs and all corresponding photographs. The expanded loader stops if any are missing. Each refit has disjoint splits, but 64 expanded test photos appeared in the original experiments. We compared the initial heatmap with the linear model on test before running the validation grid. The results cannot establish performance on a new collection.

Validation selected an ImageNet ResNet-34 with geometry augmentation, 384 × 384 RGB input and two 96 × 96 heatmaps. The winning run used Gaussian σ = 1 cell, AdamW at 0.0003 with weight decay 0.0001, batch size 8, 70 updates per epoch and seed 1. Epoch 29 gave 0.0287 mm validation MAE. The trainer selected checkpoints by equally weighting batches, including the final one-photo batch. We kept those checkpoints and weighted photos equally in the comparisons. The earlier σ = 2 model had nearly identical test MAE. The stored Apple M2 timing of 86.61 ms/image is for that earlier model’s forward pass only.

## Run the analysis

Run commands from the repository root. We used Python 3.9.6 on macOS with PyTorch 2.8.0, torchvision 0.23.0 and NumPy 1.26.4. The requirements files record the installed versions. Use an existing Jupyter frontend or VS Code with this Python kernel.

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/finalize_scale.py
python -m unittest discover -s tests -v
```

The scale check works with the tracked CSVs alone. It replays all 3,542 stored widths and OCR strings against the training vocabulary and checks the decisions by filename. It accepts 3,505 catalogue photos and 797 of 804 annotated photos. All 797 accepted legends agree with the annotations, but six calibrations differ by over 10%. Tests that depend on local images or historical folds can skip when those files are absent.

### Local inputs

The executed notebooks can be read directly. For a rerun, request the photographs and masks from the lab and the original annotations, run folders and exports from the project team. The team must arrange assessor access separately. Preserve filenames and modification times when copying the runs and exports. Only load trusted team checkpoints, since the experiment loaders read complete PyTorch checkpoint objects. There is no public bundle of images or weights in this repository.

- **Tracked data.** `data/mor_dig.csv` is the catalogue. `WL_digitalized_new.csv` contains the ordered digitizations and `original_500` membership. `WL_comparison_errors_150.csv` records repeat measurements. `scale_auto.csv` is the current export from `bd1b7fc`, `scale_auto_old.csv` the previous reference and `heatmap_grid.csv` the 18-run summary. All are under `data/`.
- **Images.** Put 3,542 JPG files under `data/images/original/` and same-stem single-channel PNG masks under `data/images/mask/`. Use the original pixel dimensions and alignment, with zero for background and positive labels for the ant. Notebook 01 also displays optional overlays in `visualize/` or `vizualize/`. `digitalize.R` records the original click protocol. Preserve the lab files locally.
- **Validation exports.** For every export below, place `predictions.csv` at `data/saved/<export>/val/predictions.csv`. Notebook 10 also reads `data/saved/final804_cpu_ms.csv`.
- **Training runs.** A run directory is `saved/<run>/`. The selected run is `grid804_lr0.0003_s1_wd0.0001`. Its `config.yaml` and `model_best.pth` suffice for landmark inference with the images and annotations.

| Analysis | Validation exports | Additional run files |
|---|---|---|
| 06 and 07 | `mean_landmarks`, `comparison_baseline40`, `comparison_augmented`, `comparison_heatmap`, `comparison_heatmap_augmented`, `comparison_efficientnet`, `comparison_efficientnet_augmented` | Original `data/WL_digitalized.csv` and `info.log` for `baseline_40epochs`, `landmarks_mlp_augmented`, `landmarks_resnet34_heatmap`, `landmarks_resnet34_heatmap_augmented`, `landmarks_efficientnet_b0`, `landmarks_efficientnet_b0_augmented` |
| 09 | `final804_heatmap_augmented` | Selected run config and weights |
| 10, historical table | The seven original exports above plus `baseline_review` and `wl_weight_005` | Original fold summaries are quoted from the archive |
| 10, expanded study | `final804_mean`, all nine runs below and the selected run | Nine `config.yaml` and `info.log` files, CPU timing CSV, configs and weights for the selected run, `final804_linear` and `final804_heatmap_augmented` |

The nine run names use the prefix `final804_` followed by `linear`, `wl005`, `augmented`, `heatmap`, `heatmap_augmented`, `efficientnet`, `efficientnet_augmented`, `ebnet_full` or `ebnet`. The historical fold tests also need `config.yaml` and `info.log` in `saved/cv_resnet34_s1_f0` through `f4` and `outputs/analysis/cv_resnet34_oof/val_errors.csv`. These files and the fold weights were unavailable for the final replay.

### Regenerate measurements and review decisions

Run notebook 10 from the top in a fresh kernel. It reads the saved validation endpoints, logs, CPU benchmarks and grid. It recomputes the mean baseline, calibration comparisons, test predictions, mirrored predictions, mask measurements, reference tables, flags, confidence intervals and figures. It runs independently of notebooks 01–09. The earlier notebooks can be executed separately. Notebook 02 defaults to replay.

Notebook 10 ignores old automatic columns in the validation inputs and writes refreshed copies under `outputs/final/validation/`. The other outputs in `outputs/final/` include `references.csv`, model reference statistics and IDs, `flags.csv`, `previous_scale_flags.csv`, `workload.csv`, `performance.csv` and `examples.csv`. Both flag files use the current rules. The comparison with the old position check used the historical code at `dcbcc3b`.

To rerun the selected landmark model alone, including conversion with the committed scales, use

```bash
python inference.py inferencer.trusted_checkpoint=true inferencer.device=cpu \
  dataloader.num_workers=0 dataloader.persistent_workers=false
```

This saves `data/saved/final_measurements/{val,test}/predictions.csv`. The columns `pred_wl_mm` and `pred_wl_mm_auto` use manual and automatic calibration respectively. The separate QC output uses `pred_wl_mm` for the supplied scale and `accepted_wl_mm` for the screened result.

### Fresh scales and new photographs

For live extraction, request the original Colab run `saved/scale_yolov8n/` from the team, including `weights/best.pt` for detection, `results.csv` for the curves in 02 and `args.yaml` for the training settings. PaddleOCR needs English detection and recognition models for ONNX Runtime. First use may download them. We could replay the stored readings locally but lacked the detector run and original OCR assets for fresh extraction.

Notebook 02 displays `data/saved/scale_yolo/legend_geometry_train.csv` if supplied for the same training images. The file for the current training split is included. To rebuild it with the live dependencies, set both `RUN_LIVE` and `RUN_LEGEND_ANALYSIS` to `True`.

```bash
python -m pip install -r requirements-scale.txt
python scripts/extract_scale.py path/to/photos --out-dir outputs/new_scales
```

The same functions in [scale_yolo.py](src/utils/scale_yolo.py) power notebook 02. Set `RUN_LIVE=True` for validation, then enable `RUN_TEST` or `RUN_EXPORT` for fresh test or catalogue readings. Leave `RUN_TRAINING=False`. The command writes a resumable raw CSV and `calibration.csv` in the chosen directory. Use a new directory when replacing OCR weights. For the catalogue, run on `data/images/original`, verify the candidate with `python scripts/finalize_scale.py --scales outputs/new_scales/calibration.csv` and review differences before replacing the team export and rerunning 09 and 10.

After running 10, keep `outputs/final/references.csv`, `model_grid804_lr0.0003_s1_wd0.0001.csv` and its `_images.csv` list together. The command requires the frozen statistics for the named run. It never estimates them from the new batch. Supply aligned masks as above. Add a `genus` or `species` column to the calibration CSV if known. Only images listed in the CSV are processed. Use unique stems.

```bash
python scripts/flag_new_images.py flag --runs grid804_lr0.0003_s1_wd0.0001 \
  --images-dir path/to/photos --masks-dir path/to/masks \
  --csv outputs/new_scales/calibration.csv --ref-dir outputs/final \
  --device cpu --out-name new_batch
```

[flag_new_images.py](scripts/flag_new_images.py) checks log WL (A), WL relative to body extent (B), and heatmap peaks and flip agreement (C). Small or unknown genera use pooled references. The team removed the earlier angle and position check and the fold-spread check; the heatmap check, previously E, is now C. The final references use training masks and 64 separate unannotated images for model scores. Missing masks leave B unavailable with these references. A mask with the wrong dimensions or channels stops processing. The script also supports separate foreground-box references via `build-references` for other applications. Those estimates were outside this evaluation.

Read `outputs/analysis/new_batch/flags.csv`. Use `needs_review` to route missing scales, alarms and incomplete scores to a person. Check the printed bar, endpoints and mask before accepting those lengths. An `ok` alarm level alone does not imply a complete measurement.

## Training and historical experiments

Existing results can be evaluated without training. For a separate repeat, `python train.py` uses the selected recipe on expanded train and validation only. Choose an unused `writer.run_name`. ImageNet initialization may require a download. Inspect the effective defaults with `python train.py --cfg job --resolve` or `python inference.py --cfg job --resolve`.

The original recipes remain under `src/configs/`. In a separate experiment directory, `bash scripts/queues/final804.sh` fits the initial models, exports validation predictions and benchmarks them. `bash scripts/queues/heatmap_grid.sh` adds 17 trials. With all logs, configs, `TRAINED` markers and validation exports present, `python -m scripts.results.tuning` rebuilds `data/heatmap_grid.csv`. These queues can reuse or write run artifacts. The grid queue refreshes validation predictions after training. A pending export or a checkpoint newer than its predictions blocks scoring.

The `cv_*` queues, `predict_oof.py` and `validate_flag_new_images.py` cover the earlier split. Each fold was excluded from weight updates but used for early stopping and checkpoint selection, so the out-of-fold scores are development estimates. `evaluate_test.py` reconstructs the fixed split from each run and protects existing outputs against accidental replacement.

## Methods

We used [ResNet](https://arxiv.org/abs/1512.03385), [EfficientNet](https://proceedings.mlr.press/v97/tan19a.html) and [EB-Net](https://doi.org/10.1016/j.ecoinf.2020.101175) ([original implementation](https://github.com/linhlevandlu/CNN_Beetles_Landmarks)). The heatmap head follows the upsampling approach in [Simple Baselines](https://arxiv.org/abs/1804.06208) with our spatial cross-entropy objective. Other references include [AdamW](https://arxiv.org/abs/1711.05101), [YOLOv8](https://docs.ultralytics.com/models/yolov8/) and [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR). The training infrastructure was adapted from the [PyTorch project template](https://github.com/Blinorot/pytorch_project_template).
