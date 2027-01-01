#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/verify_only.sh"

work_dir_arg=()
if [[ -n "${WORK_DIR:-}" ]]; then
    work_dir_arg=(--work_dir "$WORK_DIR")
fi

for language in kalamang moloko gyeli fwe; do
    for seed in 0 1 2; do
        for reasoning in yes no both; do
            command=(pixi run -e inference python scripts/translate_finetuned.py
                "$language" --translation_resource examples
                --translation_reasoning "$reasoning" --add_dict false
                --seed "$seed" "${work_dir_arg[@]}")
            emit_if_incomplete "${command[@]}" -- "${command[@]}"
        done
    done
done
