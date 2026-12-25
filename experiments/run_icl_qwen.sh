output_dir_arg=""
if [ -n "$WORK_DIR" ]; then
    output_dir_arg="--output_dir $WORK_DIR"
fi

for language in {kalamang,moloko,gyeli}; do
    for resource in {grammar,examples,parallel,none}; do
        for thinking in {"","--thinking"}; do
            echo pixi run -e inference python scripts/translate_icl.py $language $resource --model=Qwen/Qwen3.5-9B $thinking $output_dir_arg
        done
    done
done