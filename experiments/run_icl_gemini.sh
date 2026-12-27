#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/verify_only.sh"

output_dir_arg=()
if [[ -n "${WORK_DIR:-}" ]]; then
    output_dir_arg=(--output_dir "$WORK_DIR")
fi

for language in kalamang moloko gyeli fwe; do
    for resource in grammar examples parallel none; do
        for thinking in "" "--thinking"; do
            command=(pixi run -e inference python scripts/translate_icl.py
                "$language" "$resource" --model=gemini-2.5-flash
                $thinking "${output_dir_arg[@]}")
            emit_if_incomplete "${command[@]}" -- "${command[@]}"
        done
    done
done
