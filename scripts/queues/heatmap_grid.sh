#!/usr/bin/env bash
# Fixed-split validation grid for ResNet-34 heatmaps with geometric augmentation.
set -euo pipefail
cd "$(dirname "$0")/../.."
python_bin=${PYTHON:-.venv/bin/python}
annotations=data/WL_digitalized_new.csv
logs=outputs/heatmap_grid
mkdir -p "$logs"

run_trial() {
    local lr=$1 sigma=$2 decay=$3
    local run="grid804_lr${lr}_s${sigma}_wd${decay}"
    if [[ "$lr,$sigma,$decay" == "0.0003,2,0.0001" ]]; then
        run=final804_heatmap_augmented
    fi
    local folder="saved/$run"
    local predictions="data/saved/$run/val/predictions.csv"
    if [[ ! -f "$folder/TRAINED" || ! -s "$folder/model_best.pth" ]]; then
        echo "$(date) Training $run"
        "$python_bin" train.py -cn=ant_landmarks_heatmap_augmented \
            "writer.run_name=$run" writer.mode=disabled \
            trainer.epoch_len=70 trainer.save_period=1000 \
            "optimizer.lr=$lr" "loss_function.sigma=$sigma" "optimizer.weight_decay=$decay" \
            "datasets.train.annotations_path=$annotations" "datasets.val.annotations_path=$annotations" \
            '~datasets.test' > "$logs/$run.train.log" 2>&1
        test -s "$folder/model_best.pth"
        # Keep the export invalid across interruptions, even on a timestamp tie.
        touch "$folder/VALIDATION_PENDING" "$folder/TRAINED"
    fi
    if [[ -f "$folder/VALIDATION_PENDING" || ! -s "$predictions" || "$folder/model_best.pth" -nt "$predictions" ]]; then
        touch "$folder/VALIDATION_PENDING"
        if [[ -f "$predictions" ]]; then
            mv "$predictions" "$(mktemp "$logs/$run.previous.XXXXXX")"
        fi
        echo "$(date) Validating $run"
        "$python_bin" inference.py -cn=inference_ant_heatmap_augmented model.pretrained=false \
            "inferencer.from_pretrained=$folder/model_best.pth" "inferencer.save_path=$run" \
            inferencer.trusted_checkpoint=true "datasets.val.annotations_path=$annotations" \
            '~datasets.test' > "$logs/$run.val.log" 2>&1
        test -s "$predictions"
        unlink "$folder/VALIDATION_PENDING"
    fi
    echo "$(date) Complete $run"
}

for lr in 0.0003 0.0001 0.001; do
    for sigma in 2 1 3; do
        for decay in 0.0001 0.00001; do
            run_trial "$lr" "$sigma" "$decay"
        done
    done
done
