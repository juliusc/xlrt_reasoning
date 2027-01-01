#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/verify_only.sh"

rationale_model=Qwen4-35B-A3B-FP8
translation_resource=examples
morphology_resource=examples

work_dir_arg=()
if [[ -n "${WORK_DIR:-}" ]]; then
    work_dir_arg=(--work_dir "$WORK_DIR")
fi

# One training run per language, using all GPUs on the node via torchrun DDP.
# Set NUM_GPUS to match the job's --gres=gpu:N allocation.
num_gpus=${NUM_GPUS:-4}

for language in kalamang moloko gyeli fwe; do
    for seed in 0 1 2; do
        verify_command=(pixi run -e training python scripts/train.py
            "$language" --translation_resource "$translation_resource"
            --translation_reasoning both
            --morphology_resource "$morphology_resource"
            --morphology_task all --morphology_reasoning both
            --add_dict true --num_translation_rationales 8
            --rationale_model "$rationale_model" --seed "$seed" "${work_dir_arg[@]}")
        run_command=(pixi run -e training torchrun --nproc_per_node="$num_gpus"
            scripts/train.py "$language" --translation_resource "$translation_resource"
            --translation_reasoning both
            --morphology_resource "$morphology_resource"
            --morphology_task all --morphology_reasoning both
            --add_dict true --num_translation_rationales 8
            --rationale_model "$rationale_model" --seed "$seed" "${work_dir_arg[@]}")
        emit_if_incomplete "${verify_command[@]}" -- "${run_command[@]}"
    done
done
