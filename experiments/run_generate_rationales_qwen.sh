#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/verify_only.sh"

output_dir_arg=()
if [[ -n "${WORK_DIR:-}" ]]; then
    output_dir_arg=(--output-dir "$WORK_DIR")
fi

model=Qwen/Qwen3.5-9B
thinking_arg="--thinking"
num_train_translation_shards=8
num_heldout_translation_shards=1
num_train_translation_outputs=4
num_heldout_translation_outputs=1
num_morph_shards=8

for language in kalamang moloko gyeli fwe; do
    # Translation rationales: all resources; 8 train shards and 1 heldout shard.
    for resource in parallel examples grammar none; do
        for shard_index in $(seq 0 $((num_train_translation_shards - 1))); do
            command=(pixi run -e inference python scripts/generate_rationales.py
                "$language" train --mode translation --resource "$resource"
                --model="$model" "$thinking_arg" --num-outputs $num_train_translation_outputs
                --num-shards "$num_train_translation_shards"
                --shard-index "$shard_index" "${output_dir_arg[@]}")
            emit_if_incomplete "${command[@]}" -- "${command[@]}"
        done
        for shard_index in $(seq 0 $((num_heldout_translation_shards - 1))); do
            command=(pixi run -e inference python scripts/generate_rationales.py
                "$language" heldout --mode translation --resource "$resource"
                --model="$model" "$thinking_arg" --num-outputs $num_heldout_translation_outputs
                --num-shards "$num_heldout_translation_shards"
                --shard-index "$shard_index" "${output_dir_arg[@]}")
            emit_if_incomplete "${command[@]}" -- "${command[@]}"
        done
    done

    # Morphological rationales: both morph tasks, 8 train shards. Existing
    # unsharded outputs are imported automatically before new generation.
    for mode in sur_seg seg_gloss; do
        for resource in grammar examples none; do
            for shard_index in $(seq 0 $((num_morph_shards - 1))); do
                command=(pixi run -e inference python scripts/generate_rationales.py
                    "$language" train --mode "$mode" --resource "$resource"
                    --model="$model" "$thinking_arg"
                    --num-shards "$num_morph_shards"
                    --shard-index "$shard_index" "${output_dir_arg[@]}")
                emit_if_incomplete "${command[@]}" -- "${command[@]}"
            done
        done
    done
done
