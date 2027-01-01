#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/verify_only.sh"

# Generate translations with the models from run_train_all_data.sh.
# translation_reasoning=both generates both thinking and direct translations.
rationale_model=Qwen4-35B-A3B-FP8
translation_resource=examples
morphology_resource=examples

work_dir_arg=()
if [[ -n "${WORK_DIR:-}" ]]; then
    work_dir_arg=(--work_dir "$WORK_DIR")
fi

for language in kalamang moloko gyeli fwe; do
    for seed in 0 1 2; do
        command=(pixi run -e inference python scripts/translate_finetuned.py
            "$language"
            --translation_resource "$translation_resource"
            --translation_reasoning both
            --morphology_task all
            --morphology_resource "$morphology_resource"
            --morphology_reasoning both
            --add_dict true
            --num_translation_rationales 8
            --rationale_model "$rationale_model"
            --seed "$seed"
            --num_train_epochs 8
            --data_dir data
            "${work_dir_arg[@]}")
        emit_if_incomplete "${command[@]}" -- "${command[@]}"
    done
done
