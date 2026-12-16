#!/usr/bin/env bash
# Refit each distinct CNN recipe on the expanded annotations, then export validation predictions.
set -e -o pipefail
cd "$(dirname "$0")/../.."
python_bin=${PYTHON:-.venv/bin/python}
annotations=data/WL_digitalized_new.csv
mkdir -p outputs/final804
for recipe in heatmap linear wl005 augmented efficientnet efficientnet_augmented heatmap_augmented ebnet_full ebnet; do
    config=ant_landmarks
    infer=inference_ant
    extra=()
    shared=()
    case "$recipe" in
        wl005) extra+=(loss_function.wl_weight=0.05) ;;
        linear) ;;
        ebnet_full|ebnet)
            config=ant_landmarks_ebnet
            infer=inference_ant_ebnet
            if [[ "$recipe" == ebnet ]]; then
                shared+=('model.input_size=[96,128]' dataloader.num_workers=0 dataloader.persistent_workers=false)
            fi
            ;;
        *) config="ant_landmarks_$recipe"; infer="inference_ant_$recipe" ;;
    esac
    run=final804_$recipe
    folder="saved/$run"
    predictions="data/saved/$run/val/predictions.csv"
    if [[ ! -f "$folder/TRAINED" || ! -s "$folder/model_best.pth" ]]; then
        "$python_bin" train.py "-cn=$config" "writer.run_name=$run" \
            writer.mode=disabled trainer.epoch_len=70 trainer.save_period=1000 \
            "datasets.train.annotations_path=$annotations" "datasets.val.annotations_path=$annotations" \
            '~datasets.test' "${shared[@]}" "${extra[@]}" > "outputs/final804/$recipe.train.log" 2>&1
        test -s "$folder/model_best.pth"
    fi
    touch "$folder/VALIDATION_PENDING" "$folder/TRAINED"
    # A successful process must actually produce a new export.
    if [[ -f "$predictions" ]]; then
        mv "$predictions" "$(mktemp "outputs/final804/$recipe.previous.XXXXXX")"
    fi
    "$python_bin" inference.py "-cn=$infer" model.pretrained=false \
        "inferencer.from_pretrained=saved/$run/model_best.pth" "inferencer.save_path=$run" \
        inferencer.trusted_checkpoint=true "datasets.val.annotations_path=$annotations" \
        '~datasets.test' "${shared[@]}" > "outputs/final804/$recipe.val.log" 2>&1
    test -s "$predictions"
    unlink "$folder/VALIDATION_PENDING"
done
# Mean-landmark baseline on the same split (notebook 10 reads data/saved/final804_mean).
"$python_bin" mean_landmark_baseline.py --annotations "$annotations" --name final804_mean \
    > outputs/final804/mean.log 2>&1
# CPU inference time of each checkpoint on this machine (notebook 10, cost table).
"$python_bin" scripts/benchmark_cpu.py --annotations "$annotations" --out data/saved/final804_cpu_ms.csv \
    --runs final804_linear final804_wl005 final804_augmented final804_efficientnet \
    final804_efficientnet_augmented final804_heatmap final804_heatmap_augmented \
    final804_ebnet_full final804_ebnet \
    > outputs/final804/cpu.log 2>&1
