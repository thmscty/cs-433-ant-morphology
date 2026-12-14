#!/bin/bash
# 5-fold cross-validation of HeatmapLandmarkNet + geometric augmentation (seed 1): trains
# saved/cv_heatmap_aug_s1_f0 .. f4 one after another, ~10 min per fold on MPS.
#
# Same settings as cv_resnet34_s1 (40 epochs x 43 iterations, batch 8,
# early stop 10, only model_best.pth kept); only the model and loss differ
# (-cn=ant_landmarks_heatmap_augmented; joint flip p=0.5 + 5% translation on train only). Folds come from AntLandmarkDataset
# (n_folds/fold): WL-stratified folds of the fixed train+val pool, sizes
# 85/85/84/85/84. Each validation fold guides early stopping and checkpoint
# selection but receives no weight updates. The fixed test split is excluded.
#
# Usage, from the project root:
#     bash scripts/queues/cv_heatmap_aug_s1.sh            # all 5 folds
#     bash scripts/queues/cv_heatmap_aug_s1.sh 2 3        # only folds 2 and 3
#
# Logs: outputs/logs/cv_heatmap_aug_s1_f<k>.log, progress in
# outputs/logs/queue_cv_heatmap_aug.log. Then:
#     python scripts/predict_oof.py --runs cv_heatmap_aug_s1 --out-name cv_heatmap_aug_oof
#     python scripts/predict_unlabeled.py --runs cv_heatmap_aug_s1 --out-name unlabeled_cv_heatmap_aug_ensemble
cd "$(dirname "$0")/../.." || exit 1
PYTHON=${PYTHON:-.venv/bin/python}
mkdir -p outputs/logs
FOLDS=${*:-0 1 2 3 4}
for k in $FOLDS; do
  run=cv_heatmap_aug_s1_f$k
  echo "$(date '+%F %T') START $run" >> outputs/logs/queue_cv_heatmap_aug.log
  if "$PYTHON" train.py -cn=ant_landmarks_heatmap_augmented writer.run_name=$run \
      trainer.seed=1 trainer.save_period=1000 \
      datasets.train.n_folds=5 datasets.val.n_folds=5 \
      datasets.train.fold=$k datasets.val.fold=$k \
      '~datasets.test' > outputs/logs/$run.log 2>&1; then
    touch saved/$run/DONE
    echo "$(date '+%F %T') DONE $run" >> outputs/logs/queue_cv_heatmap_aug.log
  else
    echo "$(date '+%F %T') FAIL $run (see outputs/logs/$run.log)" >> outputs/logs/queue_cv_heatmap_aug.log
  fi
done
