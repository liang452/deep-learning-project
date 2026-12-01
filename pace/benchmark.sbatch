#!/usr/bin/env bash
#SBATCH --job-name=dl-benchmark
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=01:00:00
set -euo pipefail
source "$SLURM_SUBMIT_DIR/pace/common.sh"
exec "$PYTHON" -u final_project.py benchmark --config "$CONFIG" --data-root "$DATA_ROOT" \
    --output "$WORK_ROOT/benchmark" --device cuda --steps 20 --threads "${SLURM_CPUS_PER_TASK:-4}"
