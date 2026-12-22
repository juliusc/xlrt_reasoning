#!/usr/bin/env bash
# Be sure to add Slurm account and partition or pass them as env variables
# # SBATCH -A SLURM_ACCOUNT
# # SBATCH -p SLURM_PARTITION

#SBATCH --qos=gpu1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=12:00:00

set -euo pipefail

# Preserve relative paths in the generated training commands.
cd "$SLURM_SUBMIT_DIR"

: "${COMMANDS_FILE:?COMMANDS_FILE was not provided}"

mapfile -t commands < "$COMMANDS_FILE"
command="${commands[$SLURM_ARRAY_TASK_ID]}"

echo "Array task: $SLURM_ARRAY_TASK_ID"
echo "Running: $command"

bash -c "$command"