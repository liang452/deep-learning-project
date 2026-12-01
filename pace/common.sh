#!/usr/bin/env bash
# Shared path setup; source this file, do not execute it.
pace_script_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
pace_env_file="${PACE_ENV:-$pace_script_root/.env}"
if [[ -f "$pace_env_file" ]]; then
    source "$pace_env_file"
fi
PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$pace_script_root/.." && pwd)}"
WORK_ROOT="${WORK_ROOT:-$HOME/scratch/dl_project}"
DATA_ROOT="${DATA_ROOT:-$WORK_ROOT/data}"
RUN_ROOT="${RUN_ROOT:-$WORK_ROOT/training}"
RESULT_ROOT="${RESULT_ROOT:-$WORK_ROOT/evaluation}"
REPORT_ROOT="${REPORT_ROOT:-$WORK_ROOT/report}"
PYTHON="${PYTHON:-$WORK_ROOT/envs/dl_project/bin/python}"
CONFIG="${CONFIG:-$PROJECT_ROOT/configs/final.json}"
export DATA_ROOT RUN_ROOT RESULT_ROOT REPORT_ROOT
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLBACKEND=Agg
export MPLCONFIGDIR="$WORK_ROOT/cache/matplotlib"
export XDG_CACHE_HOME="$WORK_ROOT/cache"
export TORCH_HOME="$DATA_ROOT/torch-cache"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
mkdir -p "$WORK_ROOT/logs" "$WORK_ROOT/cache" "$REPORT_ROOT"
cd -- "$PROJECT_ROOT"
if [[ ! -x "$PYTHON" && "${PACE_BOOTSTRAP:-0}" != 1 ]]; then
    printf 'Python not found: %s\nRun bash pace/bootstrap.sh after loading Conda.\n' "$PYTHON" >&2
    exit 1
fi
