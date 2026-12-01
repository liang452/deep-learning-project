#!/usr/bin/env bash
set -euo pipefail
export PACE_BOOTSTRAP=1
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
if ! command -v conda >/dev/null 2>&1; then
    printf 'Load the Conda/Miniforge module provided by ICE, then rerun this script.\n' >&2
    exit 1
fi
export CONDA_PKGS_DIRS="$WORK_ROOT/cache/conda-packages"
export PIP_CACHE_DIR="$WORK_ROOT/cache/pip"
if [[ ! -x "$PYTHON" ]]; then
    conda env create --file "$PROJECT_ROOT/environment.yml" --prefix "$WORK_ROOT/envs/dl_project" --yes
else
    printf 'Reusing environment: %s\n' "$PYTHON"
fi
"$PYTHON" -m pip check
printf '\nEnvironment ready. Submit pace/prepare.sbatch to fetch the full data.\n'
