#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/verify_only.sh"

# Match the training configurations in run_train_morph.sh.
rationale_model=Qwen3.5-9B
work_dir_arg=()
if [[ -n "${WORK_DIR:-}" ]]; then
    work_dir_arg=(--work_dir "$WORK_DIR")
fi

reasoning=yes

for language in kalamang moloko gyeli fwe; do
    for seed in 0 1 2; do
        # Generate translations for models trained with morphological rationales.
        for morphology_resource in grammar examples none; do
            for morphology_task in sur_seg all; do
                command=(pixi run -e inference python scripts/translate_finetuned.py
                    "$language"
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
                    "${work_dir_arg[@]}")
                emit_if_incomplete "${command[@]}" -- "${command[@]}"
            done
        done

        # Generate translations for direct-only translation/morphology models.
        for morphology_task in sur_seg all; do
            command=(pixi run -e inference python scripts/translate_finetuned.py
                "$language"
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
                "${work_dir_arg[@]}")
            emit_if_incomplete "${command[@]}" -- "${command[@]}"
        done
    done
done
