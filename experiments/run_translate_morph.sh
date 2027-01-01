#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/verify_only.sh"

work_dir_arg=()
if [[ -n "${WORK_DIR:-}" ]]; then
    work_dir_arg=(--work_dir "$WORK_DIR")
fi

# Match the reasoning settings in run_train_morph.sh.
reasoning=yes

for language in kalamang moloko gyeli fwe; do
    for seed in 0 1 2; do
        # Generate translations for models trained with morphological rationales.
        for morphology_resource in grammar examples none; do
            for morphology_task in sur_seg all; do
                command=(pixi run -e inference python scripts/translate_finetuned.py
                    "$language" --translation_resource examples
                    --translation_reasoning "$reasoning"
                    --morphology_resource "$morphology_resource"
                    --morphology_task "$morphology_task"
                    --morphology_reasoning "$reasoning" --add_dict false
                    --seed "$seed" "${work_dir_arg[@]}")
                emit_if_incomplete "${command[@]}" -- "${command[@]}"
            done
        done

        # Generate translations for direct-only translation/morphology models.
        for morphology_task in sur_seg all; do
            command=(pixi run -e inference python scripts/translate_finetuned.py
                "$language" --translation_resource examples
                --translation_reasoning no --morphology_resource none
                --morphology_task "$morphology_task" --morphology_reasoning no
                --add_dict false --seed "$seed" "${work_dir_arg[@]}")
            emit_if_incomplete "${command[@]}" -- "${command[@]}"
        done
    done
done
