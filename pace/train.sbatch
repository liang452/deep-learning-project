#!/usr/bin/env bash
#SBATCH --job-name=dl-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-3%4
set -euo pipefail
source "$SLURM_SUBMIT_DIR/pace/common.sh"
variants=(control vocal noise combined)
variant="${variants[$SLURM_ARRAY_TASK_ID]}"
resume_flags=()
if [[ -f "$RUN_ROOT/$variant/last.pt" ]]; then
    resume_flags+=(--resume)
fi
# exec lets the Python process receive the batch-job signal and save state.
exec "$PYTHON" -u final_project.py train --config "$CONFIG" --data-root "$DATA_ROOT" \
    --output "$RUN_ROOT/$variant" --variant "$variant" --device cuda \
    --threads "${SLURM_CPUS_PER_TASK:-4}" "${resume_flags[@]}"
