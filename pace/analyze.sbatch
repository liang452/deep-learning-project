#!/usr/bin/env bash
#SBATCH --job-name=dl-analyze
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
set -euo pipefail
source "$SLURM_SUBMIT_DIR/pace/common.sh"
exec "$PYTHON" -u final_project.py analyze --config "$CONFIG" --results-root "$RESULT_ROOT" \
    --split "${EVAL_SPLIT:-test}" --output "$REPORT_ROOT/${EVAL_SPLIT:-test}"
