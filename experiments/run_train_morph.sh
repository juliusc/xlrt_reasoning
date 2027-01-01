#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/verify_only.sh"

rationale_model=Qwen3.5-9B
work_dir_arg=()
if [[ -n "${WORK_DIR:-}" ]]; then
    work_dir_arg=(--work_dir "$WORK_DIR")
fi

# One training run per command, using all GPUs on the node via torchrun DDP.
# Set NUM_GPUS to match the job's --gres=gpu:N allocation.
num_gpus=${NUM_GPUS:-4}
reasoning=yes

for language in kalamang moloko gyeli fwe; do
    for seed in 0 1 2; do
        # Translation examples with morphological rationales: sweep the morphological
        # resource and whether to use surface segmentation only or both morph tasks.
        for morphology_resource in grammar examples none; do
            for morphology_task in sur_seg all; do
                config_args=(
                    --translation_resource examples
                    --translation_reasoning "$reasoning"
                    --morphology_task "$morphology_task"
                    --morphology_resource "$morphology_resource"
                    --morphology_reasoning "$reasoning"
                    --add_dict false
                    --num_translation_rationales 4
                    --rationale_model "$rationale_model"
                    --seed "$seed"
                    --num_train_epochs 8
                    --data_dir data
                )
                verify_command=(pixi run -e training python scripts/train.py
                    "$language" "${config_args[@]}" "${work_dir_arg[@]}")
                run_command=(pixi run -e training torchrun --nproc_per_node="$num_gpus"
                    scripts/train.py "$language" "${config_args[@]}" "${work_dir_arg[@]}")
                emit_if_incomplete "${verify_command[@]}" -- "${run_command[@]}"
            done
        done

        # Direct-only translation and morphology, without reasoning traces.
        for morphology_task in sur_seg all; do
            config_args=(
                --translation_resource examples
                --translation_reasoning no
                --morphology_task "$morphology_task"
                --morphology_resource none
                --morphology_reasoning no
                --add_dict false
                --num_translation_rationales 4
                --rationale_model "$rationale_model"
                --seed "$seed"
                --num_train_epochs 8
                --data_dir data
            )
            verify_command=(pixi run -e training python scripts/train.py
                "$language" "${config_args[@]}" "${work_dir_arg[@]}")
            run_command=(pixi run -e training torchrun --nproc_per_node="$num_gpus"
                scripts/train.py "$language" "${config_args[@]}" "${work_dir_arg[@]}")
            emit_if_incomplete "${verify_command[@]}" -- "${run_command[@]}"
        done
    done
done
