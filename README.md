# Measuring Weber’s length from profile photographs

EPFL CS-433 · Ant morphology project in collaboration with the Bertelsmeier Group, Department of Ecology and Evolution (DEE), University of Lausanne (UNIL).

We estimate Weber’s length (WL) from ant profile photographs using CNN-based landmark prediction and automatic scale extraction. YOLOv8n locates the scale bar, geometric refinement measures its length and PaddleOCR reads its legend. Quality control (QC) identifies measurements requiring manual inspection.

The final report is in [cs433_ant_morphology_report.pdf](cs433_ant_morphology_report.pdf).

The main experimental results are presented in [notebook 06](notebooks/06_final_results.ipynb). All notebooks include their saved outputs.

## Installation

### 1. Clone the repository

```bash
git clone -b submission/final https://github.com/thmscty/cs-433-ant-morphology.git
cd cs-433-ant-morphology
```

### 2. Download the data and pretrained models

Download [reproduction.zip](https://drive.google.com/drive/folders/1GwckVg0PiaOIBVq50M7TuaF1xXVDWWKH?usp=sharing) from Google Drive. From the root of a fresh clone, extract it once with a timestamp-preserving tool. For example, on macOS or Linux run

```bash
unzip -n ~/Downloads/reproduction.zip
```

This skips existing files. Keep the original checkpoint dates because notebooks 05 and 06 reject checkpoints newer than their validation CSVs. Leave the optional full training archive outside the clone.

Image folders and model files after extraction

```text
data/images/
├── original/                              # 3,542 JPG photographs
├── mask/                                  # 3,542 PNG masks
└── vizualize/                             # 3,542 PNG overlays for notebook 01
saved/
├── final804_linear/model_best.pth         # Linear baseline for notebook 06
├── final804_heatmap_augmented/model_best.pth  # Initial heatmap winner for notebook 06
├── grid804_lr0.0003_s1_wd0.0001/model_best.pth  # Selected model for 05, 06 and inference
└── scale_yolov8n/weights/best.pt           # Scale detection on new photographs
```

Notebooks 03–06 also use `saved/<run>/info.log` or `config.yaml` and the validation CSVs in `data/saved/<run>/val/`. Notebook 02 uses stored scale readings by default and plots training curves from `saved/scale_yolov8n/results.csv`. Run notebook 06 before the new-photo QC command to generate its reference tables in `outputs/final/`.

### 3. Install the dependencies

Use Python 3.11. Run the following commands from the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

For fresh scale extraction or detector training, also install:

```bash
python -m pip install -r requirements-scale.txt
```

Open the notebooks in VS Code or Jupyter and select `.venv` as the Python kernel.

## Notebooks

The notebooks can be executed in the following order.

| Notebook | Description |
|---|---|
| [01 — First meeting](notebooks/01_first_meeting.ipynb) | Dataset exploration and repeated manual digitisations. |
| [02 — Scale extraction](notebooks/02_extract_scale_yolo.ipynb) | YOLO training, scale-bar refinement, OCR and calibration evaluation. |
| [03 — ResNet-34](notebooks/03_resnet34_comparison.ipynb) | Landmark prediction heads and geometric augmentation. |
| [04 — All models](notebooks/04_all_models_comparison.ipynb) | Comparison of the original landmark models. |
| [05 — New images](notebooks/05_flag_new_images.ipynb) | Quality control and evaluation on unannotated photographs. |
| [06 — Final results](notebooks/06_final_results.ipynb) | Expanded experiments, model selection, calibration, QC and catalogue agreement. |

Notebook 06 can also be executed independently. Retraining is not required.

Keep all `RUN_*` switches in notebook 02 set to `False` to reproduce the results using the stored automatic scale readings.

## Training and inference

### Landmark training

Train the default landmark model using a new run name:

```bash
python train.py writer.run_name=repeat804_heatmap_augmented
```

Inspect the training configuration without starting training:

```bash
python train.py --cfg job --resolve
```

To retrain the scale-bar detector, follow the instructions in Section 3 of notebook 02. Use a separate clone for new experiments to preserve the submitted results.

### Landmark inference

Run the selected checkpoint on the expanded validation and test sets:

```bash
python inference.py inferencer.trusted_checkpoint=true \
  inferencer.device=cpu dataloader.num_workers=0 \
  dataloader.persistent_workers=false
```

Predictions are saved in `data/saved/final_measurements/{val,test}/predictions.csv`.

### New photographs

Extract the scale of each photograph:

```bash
python scripts/extract_scale.py path/to/photos \
  --out-dir outputs/new_scales
```

To reproduce the genus-specific QC in notebook 06, prepare these inputs before running the command below.

- Add a `genus` or `species` column to `outputs/new_scales/calibration.csv`, matching rows by `image`. QC falls back to pooled statistics when the genus is unknown or has too few reference observations.
- Provide an aligned PNG mask for each photograph (e.g. `ant.png` for `ant.jpg`). The body-length check requires this mask.
- Run notebook 06 to generate the frozen QC references in `outputs/final/` (`references.csv` and `model_grid804_lr0.0003_s1_wd0.0001.csv`).

```bash
python scripts/flag_new_images.py flag \
  --runs grid804_lr0.0003_s1_wd0.0001 \
  --images-dir path/to/photos \
  --masks-dir path/to/masks \
  --csv outputs/new_scales/calibration.csv \
  --ref-dir outputs/final \
  --device cpu --out-name new_batch
```

Results are saved in `outputs/analysis/new_batch/flags.csv`. Measurements marked `needs_review` require manual inspection.

## Tests

```bash
python -m unittest discover -s tests -v
```

Three tests for an earlier five-fold cross-validation experiment are skipped when its training logs, configurations and out-of-fold predictions are unavailable. The final evaluation does not use those files.

To verify the stored calibration:

```bash
python scripts/finalize_scale.py
```

## Reproduction notes

- All 804 annotated photographs and the original annotation order are required to reconstruct the dataset split.
- Notebook 06 recomputes the final automatic WL measurements from predicted landmarks and `data/scale_auto.csv`. It ignores the older automatic calibration columns in archived prediction CSVs.
- Missing or incompatible catalogue caches are recomputed in notebook 06.
- Only load trusted model checkpoints. Fresh OCR extraction may require downloading the pretrained OCR models.
- The original and expanded experiments share some photographs. The results do not establish generalisation to an independent collection.

## References

[ResNet](https://arxiv.org/abs/1512.03385), [EfficientNet](https://proceedings.mlr.press/v97/tan19a.html), [EB-Net](https://doi.org/10.1016/j.ecoinf.2020.101175), [Simple Baselines](https://arxiv.org/abs/1804.06208), [AdamW](https://arxiv.org/abs/1711.05101), [YOLOv8](https://docs.ultralytics.com/models/yolov8/) and [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR).

The training infrastructure was adapted from the [PyTorch project template](https://github.com/Blinorot/pytorch_project_template).

We used AI to help correct documentation and notebook text, and test the reproduction workflows.
