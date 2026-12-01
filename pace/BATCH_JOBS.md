# Running the final project on PACE ICE

Run these commands from the repository root on ICE. Submit compute-intensive
work to allocated compute nodes. Scripts request one GPU per task; partition,
account, GPU type, job duration, and concurrency can be overridden using `sbatch`
options appropriate to your ICE allocation. No particular GPU entitlement or
queue wait time is assumed.

## 1. Configure paths and install the environment

```bash
cp pace/.env.example pace/.env
# Edit PROJECT_ROOT and WORK_ROOT in pace/.env for your account.
# Load the Conda/Miniforge module available on ICE if conda is not on PATH.
bash pace/bootstrap.sh
source pace/common.sh
```

The environment is installed under scratch at `$WORK_ROOT/envs/dl_project`.
Data, caches, logs, checkpoints, and report artifacts also go under scratch.
The repository's `environment.yml` remains portable across Linux and macOS;
the Linux PyTorch package provides CUDA support. The GPU job checks CUDA
availability and records the actual GPU and package versions.

## 2. Prepare all data, then benchmark on a GPU

```bash
sbatch --output="$WORK_ROOT/logs/%x-%j.out" pace/prepare.sbatch
# Wait for successful completion; confirm 86 training / 14 validation / 50 test.
sbatch --output="$WORK_ROOT/logs/%x-%j.out" pace/benchmark.sbatch
```

The full MUSDB archive must be downloaded again if the milestone archive was
deleted after extracting validation songs. Existing extracted songs are reused.
The download and extraction stages are resumable. Allow roughly 50 GB for the
archives and extracted data, plus the environment and checkpoints. Verify your
scratch quota before staging data.

Read `$WORK_ROOT/benchmark/benchmark.json`. It estimates one training run using
measured GPU steps and validation time, excluding queue waits, setup, and final
evaluation. The benchmark is separate from the four scientific runs. If an
adjustment to batch size, clip duration, or step budget is needed, change
`configs/final.json` **before** launching any of the four matched runs. Start a
new benchmark directory if rerunning with a different configuration.

## 3. Run all four controlled fine-tuning variants

```bash
sbatch --output="$WORK_ROOT/logs/%x-%A_%a.out" pace/train.sbatch
```

The array has four tasks, each using one GPU. Lower concurrency if appropriate,
e.g. `sbatch --array=0-3%1 ... pace/train.sbatch`. Re-submitting the same array
resumes `last.pt` or immediately exits for completed variants. Signals near the
walltime limit request a checkpoint after the current update. Check each
`$RUN_ROOT/<variant>/status.json`; all four must show `complete: true` before
test evaluation. Always keep the same code/configuration while resuming a run.

## 4. Freeze checkpoint selection before touching the test set

```bash
"$PYTHON" final_project.py freeze --config "$CONFIG" --run-root "$RUN_ROOT"
```

This verifies that all four models completed the same budget with matching data,
initial weights, and training settings. It locks the validation-selected
checkpoints into `selection.json`. Test evaluation rejects missing or changed
selections. H1-H3 and their analysis panels are declared in the notebook and
analysis code; do not change them in response to test results.

## 5. Evaluate the complete grid and generate results

```bash
sbatch --output="$WORK_ROOT/logs/%x-%A_%a.out" pace/evaluate.sbatch
# After all 50 tasks finish:
sbatch --output="$WORK_ROOT/logs/%x-%j.out" pace/analyze.sbatch
```

Evaluation uses five models x 50 songs x 36 conditions = **9,000 scores**. Ten
song shards per model give 50 tasks, throttled to four simultaneous GPUs. Each
task saves one CSV row per condition; re-submission skips completed rows.
Keep this shard layout fixed when resuming. Do not combine output directories
from different layouts, configurations, or checkpoint selections.

For development evaluation on the 14 validation songs, use
`sbatch --export=ALL,EVAL_SPLIT=valid ... pace/evaluate.sbatch` and likewise
`pace/analyze.sbatch`. This produces a separate 2,520-score validation study.
The old milestone outputs remain unchanged; CUDA evaluation is run consistently
for all models instead of mixing legacy CPU scores into new comparisons.

Inspect `coverage.csv` before using the numbers. The default analysis requires
every model/song/condition pair; silent/undefined metric values are still
reported via valid counts, so also inspect those counts. `--allow-partial` is
available for development and labels report completeness accordingly.

## 6. Transfer report artifacts and inspect examples

Copy `$REPORT_ROOT` and the four small training `history.csv`, `status.json`,
`manifest.json`, and `runtime.jsonl` files back to an ignored local `outputs/`
directory. Point `final_project.ipynb` to those paths for tables, figures, and
training curves. Model checkpoints and the data are needed only if regenerating
listening examples locally.

On an allocated GPU or CPU node, export automatically ranked improvements and
regressions with:

```bash
"$PYTHON" final_project.py examples --config "$CONFIG" --data-root "$DATA_ROOT" \
  --run-root "$RUN_ROOT" --split test --device cuda \
  --candidates "$REPORT_ROOT/test/listening_candidates.csv" \
  --output "$REPORT_ROOT/test/listening" --limit 2
```

Each example saves input/reference/control/combined WAV excerpts at one shared
playback scale, aligned spectrograms, and provenance. These ranked extremes
illustrate errors and successes; they do not replace the aggregate comparisons.

Official resources: [PACE](https://pace.gatech.edu/),
[access and cluster overview](https://pace.gatech.edu/participation/).
