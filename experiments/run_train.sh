# Working directory per run, forwarded to train.py's --work_dir:
# rationale inputs are read from <work_dir>/rationale, models written to <work_dir>/model.
work_dir_arg=""
if [ -n "$WORK_DIR" ]; then
    work_dir_arg="--work_dir $WORK_DIR"
fi

# One training run per command, using all GPUs on the node via torchrun DDP.
# Set NUM_GPUS to match the job's --gres=gpu:N allocation.
num_gpus=${NUM_GPUS:-4}

# Reasoning traces for the translation rows: yes / no / both
reasoning=yes

for language in {kalamang,moloko,gyeli}; do
    for resource in {grammar,examples,parallel,none}; do
        echo pixi run -e training torchrun --nproc_per_node=$num_gpus scripts/train.py \
            $language \
            --translation_resource $resource \
            --translation_reasoning $reasoning \
            $work_dir_arg
    done
done