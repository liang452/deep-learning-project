#!/usr/bin/env bash
#SBATCH --job-name=dl-data
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
set -euo pipefail
source "$SLURM_SUBMIT_DIR/pace/common.sh"
exec "$PYTHON" -u final_project.py prepare --data-root "$DATA_ROOT" --download
