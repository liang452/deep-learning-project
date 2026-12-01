#!/usr/bin/env bash
#SBATCH --job-name=dl-evaluate
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --array=0-49%4
set -euo pipefail
source "$SLURM_SUBMIT_DIR/pace/common.sh"
models=(pretrained control vocal noise combined)
shards=10
model="${models[$((SLURM_ARRAY_TASK_ID / shards))]}"
shard="$((SLURM_ARRAY_TASK_ID % shards))"
exec "$PYTHON" -u final_project.py evaluate --config "$CONFIG" --data-root "$DATA_ROOT" \
    --run-root "$RUN_ROOT" --results-root "$RESULT_ROOT" --model "$model" \
    --split "${EVAL_SPLIT:-test}" --device cuda --shard-index "$shard" --num-shards "$shards" \
    --threads "${SLURM_CPUS_PER_TASK:-4}"
