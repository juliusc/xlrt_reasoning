#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/verify_only.sh"

# Match the training configurations in run_train_translation_resource.sh.
rationale_model=Qwen3.5-9B
work_dir_arg=()
if [[ -n "${WORK_DIR:-}" ]]; then
    work_dir_arg=(--work_dir "$WORK_DIR")
fi

reasoning=yes

for language in kalamang moloko gyeli fwe; do
    for seed in 0 1 2; do
        for resource in grammar examples parallel none; do
            for add_dict in false true; do
                command=(pixi run -e inference python scripts/translate_finetuned.py
                    "$language"
                    --translation_resource "$resource"
                    --translation_reasoning "$reasoning"
                    --morphology_task none
                    --add_dict "$add_dict"
                    --num_translation_rationales 4
                    --rationale_model "$rationale_model"
                    --seed "$seed"
                    --num_train_epochs 8
                    --data_dir data
                    "${work_dir_arg[@]}")
                emit_if_incomplete "${command[@]}" -- "${command[@]}"
            done
        done
    done
done
