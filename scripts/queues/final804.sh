#!/usr/bin/env bash
# Refit each distinct CNN recipe on the expanded annotations, then export validation predictions.
set -e -o pipefail
cd "$(dirname "$0")/../.."
python_bin=${PYTHON:-.venv/bin/python}
annotations=data/WL_digitalized_new.csv
mkdir -p outputs/final804
for recipe in heatmap linear wl005 augmented efficientnet efficientnet_augmented heatmap_augmented; do
    config=ant_landmarks
    infer=inference_ant
    extra=()
    case "$recipe" in
        wl005) extra+=(loss_function.wl_weight=0.05) ;;
        linear) ;;
        *) config="ant_landmarks_$recipe"; infer="inference_ant_$recipe" ;;
    esac
    run=final804_$recipe
    if [[ ! -f "saved/$run/TRAINED" ]]; then
        "$python_bin" train.py "-cn=$config" "writer.run_name=$run" \
            writer.mode=disabled trainer.epoch_len=70 trainer.save_period=1000 \
            "datasets.train.annotations_path=$annotations" "datasets.val.annotations_path=$annotations" \
            '~datasets.test' "${extra[@]}" > "outputs/final804/$recipe.train.log" 2>&1
        touch "saved/$run/TRAINED"
    fi
    "$python_bin" inference.py "-cn=$infer" model.pretrained=false \
        "inferencer.from_pretrained=saved/$run/model_best.pth" "inferencer.save_path=$run" \
        inferencer.trusted_checkpoint=true "datasets.val.annotations_path=$annotations" \
        '~datasets.test' > "outputs/final804/$recipe.val.log" 2>&1
done
# Mean-landmark baseline on the same split (notebook 10 reads data/saved/final804_mean).
"$python_bin" mean_landmark_baseline.py --annotations "$annotations" --name final804_mean \
    > outputs/final804/mean.log 2>&1
