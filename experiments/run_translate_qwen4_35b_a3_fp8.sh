#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/verify_only.sh"

# Generate translations with the models from run_train_qwen4_35b_a3_fp8.sh.
rationale_model=Qwen4-35B-A3B-FP8

work_dir_arg=()
if [[ -n "${WORK_DIR:-}" ]]; then
    work_dir_arg=(--work_dir "$WORK_DIR")
fi

for language in kalamang moloko gyeli fwe; do
    for seed in 0 1 2; do
        command=(pixi run -e inference python scripts/translate_finetuned.py
            "$language"
            --translation_resource examples
            --translation_reasoning yes
            --morphology_task none
            --add_dict false
            --num_translation_rationales 4
            --rationale_model "$rationale_model"
            --seed "$seed"
            --num_train_epochs 8
            --data_dir data
            "${work_dir_arg[@]}")
        emit_if_incomplete "${command[@]}" -- "${command[@]}"
    done
done
