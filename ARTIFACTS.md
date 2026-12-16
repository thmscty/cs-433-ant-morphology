# Reproduction files

Paths are relative to the repository root unless shown with `~`. These checksums describe the team's local files. Drive availability and assessor permissions have not been verified. See the [replay instructions](README.md#reproduce-the-results).

## Request separately

| File or directory | When needed |
|---|---|
| `data/images/original/*.jpg` | Lab photographs for notebook execution, inference and training. Keep all 3,542 for full replay. |
| `data/images/mask/*.png` | 3,542 aligned masks for inventory and the mask extent check in 09 and 10. |
| `data/images/vizualize/` | Optional overlays for 01. The local copy contains 1,388. |
| `data/WL_digitalized.csv` | Original 500 annotations for historical training, fold tests and the optional release audit in 01. Copy unchanged from the team's `outputs/eda/inputs/WL_digitalized.csv`. |
| `saved/grid804_lr0.0003_s1_wd0.0001/model_best.pth` | Selected landmark model for 09, 10, standalone inference and new batches. |
| `saved/final804_linear/model_best.pth`, `saved/final804_heatmap_augmented/model_best.pth` | Additional test comparison in 10. The other grid checkpoints are unnecessary for replay. |
| `outputs/final/references.csv`, `model_grid804_lr0.0003_s1_wd0.0001.csv` and its `_images.csv` in the same folder | Frozen A/B and C statistics and 64 reference IDs for standalone QC. Notebook 10 regenerates these. |
| `outputs/final/catalogue/{pixels,masks}.{csv,json}` | Optional paired caches. Preserve image and mask modification times to nanosecond precision for reuse. A cache miss triggers recomputation. |
| `outputs/final/catalogue/measurements.csv` | Optional per-photo export for recalculating agreement and coverage without inference. |
| `~/.paddlex/official_models/PP-OCRv6_medium_{det,rec}_onnx/` | Live OCR only. Both complete model folders including inference metadata worked locally. Original export versions are unknown. Obtain through PaddleOCR or an authorised offline copy. |

The historical ResNet fold archive is missing locally. For those checks request `saved/cv_resnet34_s1_f0/` through `f4/` with `config.yaml` and `info.log`, plus `outputs/analysis/cv_resnet34_oof/val_errors.csv`. Repeating fold inference also requires each fold's weights. Fresh landmark training may need ImageNet backbone weights from torchvision.

## Included in Git

The catalogue (`mor_dig.RData` and `data/mor_dig.csv`), expanded annotations, 150 repeat pairs, both scale exports and the 18-run grid are tracked. So are validation predictions under `data/saved/<run>/val/`, the CPU timing CSV, training configs, logs and provenance under `saved/<run>/`. Keep `saved/` and `data/saved/` distinct. The detector run includes `saved/scale_yolov8n/{weights/best.pt,args.yaml,results.csv}`. Training legend geometry is in `data/saved/scale_yolo/legend_geometry_train.csv`.

## Checkpoint timestamps

If a download makes archived weights newer than their validation CSVs, the stale-export guard stops replay. **Only for the three original checkpoints**, verify their SHA-256 values below and check that the tracked validation files are unchanged. Then restore the source modification times (UTC, whole seconds) from the repository root. Never backdate new weights.

```bash
TZ=UTC touch -c -m -t 202612071844.44 saved/final804_linear/model_best.pth
TZ=UTC touch -c -m -t 202612072330.39 saved/final804_heatmap_augmented/model_best.pth
TZ=UTC touch -c -m -t 202612130108.39 saved/grid804_lr0.0003_s1_wd0.0001/model_best.pth
```

## SHA-256

For individual files compare the hash of the bytes before running any notebook. The two collection hashes use the sorted filenames and file hashes as computed below. A Drive transfer that changes only timestamps preserves these hashes but may invalidate a cache.

```python
from hashlib import sha256
from pathlib import Path

for folder, pattern in [("original", "*.jpg"), ("mask", "*.png")]:
    files = sorted((Path("data/images") / folder).glob(pattern))
    rows = "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files)
    print(folder, len(files), sha256(rows.encode()).hexdigest())
```

```text
66c926acfe34484a80835464ceb52e4cfef26583c6a3c53d6dd71e5ae29427fa  data/images/original/
bd8243bb7f2315fe23b022522e63d600b9d638996334a3b3060ee64570514d90  data/images/mask/
8cd6fdad9521f65e3735db528e8fbf7ad3f0a8a6f617aaf7b36cc7a0b8ffce0d  saved/scale_yolov8n/weights/best.pt
cd66ec943e59a902be1170109d4ee328a29e7d1be6642f0b5d86de5311efcbf0  saved/grid804_lr0.0003_s1_wd0.0001/model_best.pth
658086f19317d26669dba1415bdb1e842febe101007094aa4c4634c365607e28  saved/final804_linear/model_best.pth
8beb11cce768b61e247ef1d557fa8d7f9a1aa4f10996140c4430af0f175d630a  saved/final804_heatmap_augmented/model_best.pth
7f6688b32427af8d141a28753f5d15085c7f8db4a13e6519393fe44e89723e28  data/WL_digitalized.csv
b08f939e37d443caccd9e6aa54b30049ad6a542c75e792fa7b1a915d5aee554c  outputs/final/references.csv
14d16370d98d78a3b13326cf8efd904173530963b2a820bffe2e7de40bc94333  outputs/final/model_grid804_lr0.0003_s1_wd0.0001.csv
4f3d11bd4dedda2693c4355531858bccf17e04e1722e83bd441fd4a131bf325d  outputs/final/model_grid804_lr0.0003_s1_wd0.0001_images.csv
f14e73583a3acf06a6fa6273c63cf43642f8af0371aaa5901bf0f30ac8311dd3  outputs/final/catalogue/pixels.csv
a56985c9df25b74f1fa418a885900db349c1af97528131fb14d4b7c9fcda99cc  outputs/final/catalogue/pixels.json
6db61d3a047482d43d49985cfdeac375d6d7573f3cd3b1a9d2d911373a5c2c28  outputs/final/catalogue/masks.csv
50914393c0613aa2a6860dabcfd5dfa2c253ffbba01668d66a45e3096df487e7  outputs/final/catalogue/masks.json
2dbd304893cb5c14049016c59dab75dda17b73e14aea34a507dfa754fd72cf84  outputs/final/catalogue/measurements.csv
ca3224f4b08eb37c62b0728ac3d3d2ebffa2a7e7b901c9e5b0ab9ae816f4344f  outputs/final/flags.csv
fbb3eb4f2af4e052c6d9dcbf0cf815c0f99782d1c4dd114979031e460358e5ad  data/WL_digitalized_new.csv
645b46741998b456873b3c4f4bfaeb947d34246510609e10679596b816bc45c1  data/scale_auto.csv
dd0d95dfb789401623a2c6cd8b6398cb391fe50a9d7f77b069f8a9b71787bc7f  data/scale_auto_old.csv
eb13b44b25bb36f89528b68720af8a61d9cf381176107f465db1757b65d086e1  ~/.paddlex/official_models/PP-OCRv6_medium_det_onnx/inference.onnx
9c09abf0957f7968c7586464b7397b84ad2387a0497a351af40e9acc71b673ba  ~/.paddlex/official_models/PP-OCRv6_medium_rec_onnx/inference.onnx
```
