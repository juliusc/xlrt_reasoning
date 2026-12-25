output_dir_arg=""
if [ -n "$WORK_DIR" ]; then
    output_dir_arg="--output_dir $WORK_DIR"
fi

for language in {kalamang,moloko,gyeli}; do
    for resource in {grammar,examples,parallel,none}; do
        for thinking in {"","--thinking"}; do
            pixi run python scripts/translate_icl.py $language $resource --model=gemini-2.5-flash $thinking $output_dir_arg
        done
    done
done