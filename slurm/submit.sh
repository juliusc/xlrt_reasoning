#!/usr/bin/env bash
set -euo pipefail

# These env variables must be set:
# SLURM_ACCOUNT
# SLURM_PARTITION
# NUM_GPUS

if (( $# != 2 )); then
    echo "Usage: $0 COMMAND_GENERATOR_SCRIPT OUTPUT_DIRECTORY" >&2
    exit 2
fi

generator=$1
output_dir=$2

if [[ ! -f "$generator" ]]; then
    echo "Generator script not found: $generator" >&2
    exit 1
fi

# Create the output directory if necessary, then resolve its absolute path
# so array tasks can find it regardless of their working directory.
mkdir -p -- "$output_dir"
output_dir=$(cd -- "$output_dir" && pwd)

# Example: command_generating_script_20261222-153045.txt
generator_basename=$(basename -- "$generator")
script_name=${generator_basename%.*}
timestamp=$(date +%Y%m%d-%H%M%S)
commands_file="$output_dir/${script_name}_${timestamp}.txt"

# Store SLURM logs underneath the requested output/work directory.
log_dir="$output_dir/logs/${script_name}_${timestamp}"
mkdir -p -- "$log_dir"

if ! bash "$generator" > "$commands_file"; then
    rm -f -- "$commands_file"
    echo "Command generator failed: $generator" >&2
    exit 1
fi

mapfile -t commands < "$commands_file"
count=${#commands[@]}

if (( count == 0 )); then
    rm -f -- "$commands_file"
    echo "All outputs are complete; no jobs to submit"
    exit 0
fi

echo "Generated $count commands in $commands_file"
echo "SLURM logs will be written to $log_dir"

# sbatch parses #SBATCH directives before the job starts, so dynamic values
# must be passed here as command-line arguments instead.
sbatch_args=(--gres="gpu:${NUM_GPUS:-4}")
if [[ -n "${SLURM_ACCOUNT:-}" ]]; then
    sbatch_args+=(--account="$SLURM_ACCOUNT")
fi
if [[ -n "${SLURM_PARTITION:-}" ]]; then
    sbatch_args+=(--partition="$SLURM_PARTITION")
fi

# Depend on all jobs currently pending or running for this user. %F maps
# every array task to its parent array job ID; sort removes duplicates.
previous_jobs=$(squeue -h -u "$(id -un)" -o "%F" | sort -u | paste -sd: -)
if [[ -n "$previous_jobs" ]]; then
    sbatch_args+=(--dependency="afterany:$previous_jobs")
    echo "Waiting for previously submitted jobs: $previous_jobs"
fi

sbatch \
    "${sbatch_args[@]}" \
    --job-name="$script_name" \
    --output="$log_dir/%x-%A_%a.log" \
    --export="ALL,COMMANDS_FILE=$commands_file" \
    --array="0-$((count - 1))" \
    slurm/train_array.slurm
