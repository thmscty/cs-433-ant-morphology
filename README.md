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
└── metadata.csv          # Optional metadata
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
