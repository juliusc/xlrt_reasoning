export XDG_CACHE_HOME=/rds/user/jncc3/hpc-work/.cache
export SLURM_ACCOUNT=vlachos-fb-sra-sl2-gpu
export SLURM_PARTITION=ampere
export WORK_DIR=/rds/user/jncc3/hpc-work/xlrt_reasoning
export SLURM_DIR=/rds/user/jncc3/hpc-work/xlrt_reasoning/work
# Needed to due nvcc version mismatch. Alternatively, I can go look at the workers and
# see if they have other versions available.
export VLLM_USE_FLASHINFER_SAMPLER=0

mkdir -p $WORK_DIR


# bash experiments/run_icl_gemini.sh $WORK_DIR
bash slurm/submit.sh experiments/run_icl_qwen.sh $SLURM_DIR
bash slurm/submit.sh experiments/run_generate_rationales_qwen.sh $SLURM_DIR
bash slurm/submit.sh experiments/run_train.sh $SLURM_DIR