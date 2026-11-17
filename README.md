# cs-433-ant-morphology

Computer vision for ant morphology: segmentation, keypoint detection and classification of ant specimen images, and extraction of morphometric traits (head width, Weber's length, scape index, …).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Project layout

| Path | Contents |
|---|---|
| `data/raw/` | Original images and `metadata.csv` (never modified) |
| `data/interim/` | Cleaned / cropped / resized intermediate data |
| `data/processed/` | Model-ready train / val / test sets |
| `data/annotations/` | Keypoints, masks, bounding boxes, labels |
| `data/splits/` | Train/val/test lists (split by specimen or species to avoid leakage) |
| `notebooks/` | Exploration, annotation QC, baseline, results analysis |
| `src/` | Library code (data, annotation, models, training, evaluation, morphometrics, visualization, utils) |
| `configs/` | Data, model and experiment configs |
| `scripts/` | CLI entry points |
| `experiments/` | One folder per run: config copy, logs, metrics |
| `models/` | Checkpoints and final weights |
| `outputs/` | Predictions, measurements, figures |
| `tests/` | Unit tests |
| `docs/` | Annotation guidelines, data sources, reports |

## Reproducing results

```bash
python scripts/prepare_data.py
python scripts/train.py
python scripts/evaluate.py
python scripts/predict.py
python scripts/extract_measurements.py
```
