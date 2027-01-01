#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/verify_only.sh"

work_dir_arg=()
if [[ -n "${WORK_DIR:-}" ]]; then
    work_dir_arg=(--work_dir "$WORK_DIR")
fi

# Match the default training configuration in run_train.sh.
reasoning=yes

for language in kalamang moloko gyeli fwe; do
    for seed in 0 1 2; do
        for resource in grammar examples parallel none; do
            for add_dict in false true; do
                command=(pixi run -e inference python scripts/translate_finetuned.py
                    "$language" --translation_resource "$resource"
                    --translation_reasoning "$reasoning" --add_dict "$add_dict"
                    --seed "$seed" "${work_dir_arg[@]}")
                emit_if_incomplete "${command[@]}" -- "${command[@]}"
            done
        done
    done
done
