output_dir_arg=""
if [ -n "$WORK_DIR" ]; then
    output_dir_arg="--output-dir $WORK_DIR"
fi

model=Qwen/Qwen3.5-9B
thinking_arg="--thinking"
num_translation_shards=8

for language in {kalamang,moloko,gyeli}; do
    # Translation rationales: all resources, train + heldout, 8 shards each.
    for resource in {parallel,examples,grammar,none}; do
        for split in {train,heldout}; do
            for shard_index in $(seq 0 $((num_translation_shards - 1))); do
                echo pixi run -e inference python scripts/generate_rationales.py "$language" "$split" --mode translation --resource "$resource" --model="$model" $thinking_arg --num-shards "$num_translation_shards" --shard-index "$shard_index" $output_dir_arg
            done
        done
    done

    # Morphological rationales: both morph tasks, examples/none resources, train only.
    for mode in {sur_seg,seg_gloss}; do
        for resource in {examples,none}; do
            echo pixi run -e inference python scripts/generate_rationales.py "$language" train --mode "$mode" --resource "$resource" --model="$model" $thinking_arg $output_dir_arg
        done
    done
done