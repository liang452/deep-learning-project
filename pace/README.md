# PACE ICE: notebook-first workflow

The normal workflow uses **final_project.ipynb running in an ICE GPU-backed
Jupyter session**. You do not need to edit `pace/.env`, activate an environment
in a terminal, or submit `sbatch` commands.

## 1. Launch Jupyter on ICE

Open [ICE Open OnDemand](https://ondemand-ice.pace.gatech.edu/), sign in, and
launch Jupyter on an allocated NVIDIA GPU node using the resources available to
your account. Choose enough walltime to include initial setup and downloads.
Authentication and requesting cluster resources are the steps the notebook
cannot perform for you.

## 2. Open the notebook and load its source

If the latest repository is already on ICE, open `final_project.ipynb` there.
Otherwise use Jupyter's upload button to upload these two files into the same
folder:

- `final_project.ipynb`
- `final_project_source.zip` (generated locally under `outputs/distribution/`)

The first cell verifies and extracts the small source bundle automatically. It
contains code/configuration only, without datasets, checkpoints, credentials, or
saved notebook audio. No git or unzip commands are needed.

## 3. Let the notebook prepare the environment

Run the first two code cells with the available Python kernel. Setup detects
scratch storage and reuses a compatible Python environment. If needed, it finds
Conda or installs checksum-verified Miniforge into scratch, creates the isolated
`dl_project` environment, and registers its Jupyter kernel.

When prompted, choose **Python (dl_project - ICE)** in the kernel menu, then
rerun from the top. This one kernel switch is necessary: an installation cell
cannot change the Python executable of its own running kernel. If already using
a compatible project kernel, there is nothing to switch.

## 4. Run the experiment from the notebook

Set `RUN_EXPERIMENTS = True` in the settings cell. Scratch paths are automatic;
`WORK_ROOT` needs changing only if your account has a different storage layout.
All other settings have shared defaults and can be inspected/changed in that
cell before starting the four matched runs.

The remaining cells perform:

1. Actual GPU detection and synthetic augmentation checks.
2. Resumable full-dataset downloads/extraction and pretrained-weight caching.
3. A short GPU benchmark with estimated training time.
4. All four training variants **sequentially on the allocated GPU**, with progress
   bars, checkpoints, and automatic resume. Inspect the benchmark before running
   the training cell if you want to adjust the common budget.
5. Checkpoint selection freeze before the official test split.
6. All five models on the 9,000-condition final grid, with per-condition saving.
7. Figures, tables, paired comparisons, within/outside-range analysis, and H1-H3.
8. Matched listening examples and an artifact ZIP with a download link.

You can run cells one at a time, or use Run All after reviewing the recipe and
benchmark. The notebook checks that it can see a CUDA GPU before starting long
work, so a local Mac kernel cannot accidentally run the full training sequence.

## 5. Resume and download results

The notebook's allocation still has a walltime limit. A kernel restart or expired
allocation stops computation; browser disconnection alone generally does not.
Open a new GPU session, select the project kernel, and rerun the notebook with
the same `EXPERIMENT`, settings, and source code. Dataset downloads resume,
completed stages are reused, training resumes from `last.pt`, and evaluation
skips saved song-condition rows.

Regular training checkpoints are every 100 updates. A forced termination may
lose updates after the latest checkpoint. Evaluation loses at most the current
song-condition computation. Do not change scientific settings/code while
resuming an existing experiment; use a new `EXPERIMENT` name for a new recipe.

The last cell provides `final_report_artifacts.zip`, including report plots,
CSVs, listening clips, and small training logs, with no large model checkpoints.
For local analysis, upload/copy that ZIP beside the notebook on your Mac and run
with `RUN_EXPERIMENTS = False`; the notebook imports and displays it automatically.

## Optional batch execution

The CLI and Slurm scripts are retained as an optional alternative for independent
queued jobs or parallel GPU runs. They are not required by the notebook workflow.
The original batch instructions are in `BATCH_JOBS.md` in the full repository.

Official resources: [PACE Jupyter instructions](https://docs.pace.gatech.edu/training/img/py101-connect.pdf),
[PACE ICE](https://pace.gatech.edu/ice-cluster/), and
[Miniforge](https://github.com/conda-forge/miniforge).
