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
