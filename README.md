# Open-Unmix robust vocal separation

CS 4644/7643 project on vocal attenuation and environmental-noise augmentation.
The completed milestone is an inference-only pretrained UMXHQ validation baseline
in [milestone.ipynb](milestone.ipynb). The separate
[final_project.ipynb](final_project.ipynb) now runs the entire final-project
workflow inside its Python kernel, including environment setup, downloads,
benchmarking, training, evaluation, and report generation.

## Final project: open the notebook on ICE

Follow the short [notebook setup guide](pace/README.md):

1. Launch a GPU-backed Jupyter session through ICE Open OnDemand.
2. Open `final_project.ipynb`. If the latest repository is not already on ICE,
   upload the notebook and `final_project_source.zip` beside it using Jupyter's
   upload button. The ZIP is generated under `outputs/distribution/`.
3. Run the setup cells. They detect scratch storage, prepare Conda automatically
   when needed, and register `dl_project`. Select that kernel once if prompted.
4. Set `RUN_EXPERIMENTS = True` and run the remaining cells. No PACE terminal
   commands, `pace/.env` edits, or `sbatch` submissions are required.

The notebook runs all four matched variants sequentially on its allocated GPU,
freezes their validation-selected checkpoints, and evaluates pretrained UMXHQ
plus those models on the same 9,000-condition test grid. Cells generate tables,
training curves, heatmaps, robustness curves, paired improvements with
variability, H1-H3 evidence, and listening examples. The final cell provides a
ZIP download link with report artifacts and small training logs.

The allocation still has a walltime limit. Reopen a GPU notebook session and
rerun the same experiment to resume data preparation, training, and evaluation.
A forced termination can lose updates since the latest training checkpoint
(every 100 updates), or the current evaluation condition. The CLI/Slurm route
remains optional for independently queued/parallel jobs, documented in
[pace/BATCH_JOBS.md](pace/BATCH_JOBS.md) in the full repository.

For local analysis, put the downloaded `final_report_artifacts.zip` beside the
notebook and run with `RUN_EXPERIMENTS = False`. It imports the results
without manually configuring paths. A local Mac kernel cannot start the full
GPU sequence.

The default fine-tuning recipe is full-network float32 training with Adam
(LR 1e-4, weight decay 1e-5), six-second clips, batch 8, 4,000 optimizer updates,
cosine LR decay to 10%, and gradient norm clipping at 5. It retains UMXHQ's
three-layer BiLSTM and dropout 0.4, uses magnitude-STFT MSE, and applies the same
source gains/channel swaps/random remixing to all variants. Additional gain
and SNR are uniform in dB in the documented ranges, each independently active
with probability 0.5 in its corresponding variants.

Every run is selected using the same fixed, in-range clean/quiet/noisy/combined
validation panel (two clips per validation song) every 250 updates and at the
final update. There is no variant-dependent early stopping: all four runs use
the same update budget. `best.pt` holds the lowest-validation-MSE vocal weights;
`last.pt` also contains optimizer, schedule, sample progress, and RNG state.
CUDA timing and a feasible queue schedule must be established by the ICE
benchmark; these defaults are starting choices, not measured final results.

Final-project modules:

| File | Responsibility |
| --- | --- |
| `notebook_setup.py` | Source ZIP, automatic scratch/Conda setup, and kernel registration |
| `notebook_workflow.py` | Direct notebook execution, stage resume, result import/export |
| `final_config.py`, `configs/final.json` | Shared defaults; notebook overrides saved per experiment |
| `final_data.py` | Full splits, source augmentation, deterministic clips, noise separation |
| `final_training.py` | Training, fixed-panel selection, checkpointing, resumable state |
| `final_evaluation.py` | Frozen checkpoint selection and consistent sharded scoring |
| `final_analysis.py` | Paired comparisons, within/outside-range evidence, report plots |
| `final_qualitative.py` | Matched listening excerpts and spectrograms |
| `final_project.py` | CLI: prepare, benchmark, train, freeze, evaluate, analyze, examples |

The primary H1-H3 comparisons average relevant grid cells within each song
before aggregating across songs. In-range and outside-training-range panels
are reported separately. Song-bootstrap intervals do not estimate variability
across training seeds, and their descriptive signs are not a multiple-testing
correction. The held-out noise pool is shared by validation and test evaluation:
it is excluded from training, but is not a new pool unseen during selection.
CPU tests verify identical weights after interrupted/resumed training. GPU
execution and interruption/resume should be checked in the ICE benchmark;
bit-for-bit identity across different GPUs or library versions is not assumed.

The final report needs 6–8 pages of main text, a <=300-word abstract with real
headline results, complete training/hardware details, an explicit Data section,
ablations/H1-H3, failure analysis, references, and actual team contributions.
The provided deadline is December 4, 2026 at 11:59 p.m. ET. Report artifact
generation does not invent experiment outcomes or member contributions.

## Set up with Conda

From the cloned repository's root (Conda/Miniforge must already be installed):

```bash
conda env create -f environment.yml
conda activate dl_project
python -m ipykernel install --sys-prefix --name dl_project --display-name "Python (dl_project)"
jupyter lab milestone.ipynb
```

In VS Code, choose `dl_project` using **Select Kernel → Python Environments**.
The environment uses Python 3.12 and matching
PyTorch/Torchaudio versions. No user-specific paths are committed. To update an
existing environment after dependency changes:

```bash
conda env update -f environment.yml --name dl_project --prune
```

## Data and execution

The following sections describe the preserved **milestone** protocol. The final
workflow above extends it to training and official test evaluation in separate
directories; it does not change the old results or pipeline.

1. Run the synthetic checks in the notebook.
2. Set `DOWNLOAD_DATA = True` to download the official archives once. Downloads
   stream to disk and resume interrupted transfers if the server supports ranges.
   MUSDB18-HQ is about 22.7 GB and MUSAN about 11 GB; allow roughly 45 GB free during
   setup. Only the 14 validation songs and MUSAN noise are extracted. The default
   `KEEP_ARCHIVES = False` removes archives after successful extraction.
3. Inspect the fixed 30-second, one-song pilot, including achieved gain/SNR, audio,
   and actual model scores. These excerpt scores are separate from full results.
4. Set `RUN_FULL_GRID = True` to run/resume all 504 full-song conditions.
5. Generate the baseline table, paired changes, and heatmaps in the final cells.

Manual data placement is also supported:

```text
data/
  musdb18-hq/train/<song>/{vocals,bass,drums,other,mixture}.wav
  musan/noise/<collection>/<recording>.wav
```

Dataset sources and usage terms: [MUSDB18-HQ](https://zenodo.org/records/3338373)
(educational/noncommercial) and [MUSAN](https://www.openslr.org/17/) (CC BY 4.0).
The official test split is never loaded. Dataset audio, model caches, environments,
and outputs are ignored by Git.

## Fixed evaluation protocol

- Standard 14-song MUSDB validation list, obtained from pinned `musdb` configuration.
- Vocal gains: 0, -3, -6, -9, -12, -18 dB.
- Music-to-noise SNRs: no noise, +20, +15, +10, +5, 0 dB.
- Planned future training ranges: -12 to -3 dB gain; +5 to +20 dB SNR. The -18 dB
  gain and 0 dB SNR conditions are outside those ranges.
- A deterministic 20% of MUSAN noise WAV recordings is held out. The same recording
  and offset are used for all noisy conditions of a song. Short noise repeats;
  stereo noise is downmixed, then duplicated to stereo. Save `noise_split.json`
  and exclude its validation recordings from future training.
- Apply gain to vocals and reference, compute SNR against the resulting music,
  then jointly rescale mixture/reference to avoid clipping. Clean is the sum of
  all four original stems with 0 dB vocal gain, followed by shared peak scaling.
- CPU inference uses only the UMXHQ vocal model, a residual source, one Wiener
  iteration, a 300-frame Wiener window, and 20-second blocks with one second of
  context on each side, trimmed before concatenation. This limits memory but
  changes full-track BiLSTM context. Use the same reconstruction for comparisons.
- If a chunk returns nonfinite audio, retry that chunk with the same float32
  neural predictions and double-precision Wiener filtering. Successful ordinary
  chunks are unchanged. Retried chunk start times are recorded in each new CSV
  row; older rows without that field used the original finite float32 path.
  A persistently invalid result raises an error with its song and condition.
- SDR: `museval` BSS Eval v4 stereo vocal source-image SDR, global 512-tap filters,
  1-second windows/hop, median of finite windows per song.
- SI-SDR: `fast_bss_eval`, remove each channel's mean, concatenate stereo channels,
  fit a single shared scale across the complete song, clamp to +/-100 dB.
- Entirely silent references/estimates are flagged with missing scores. CSVs retain
  statuses and valid counts. Means/sample standard deviations are across songs.
- Paired changes are **stress minus clean** for the same song, not training gains.

These are preliminary development results. Validation songs have been used for
model selection in this model family; reserve the official test split for the
final comparison. The chunked reconstruction and metric protocol are explicit
and should not be assumed to reproduce published full-context test benchmarks.

## Outputs and resuming

`outputs/pilot_30s_v1/` contains the augmentation checks, sanity-check figure, and
excerpt-only pilot scores. `outputs/validation_full_v1/` contains:

| File | Contents |
| --- | --- |
| `manifest.json` | Settings, input/code/model hashes, package versions, song list |
| `noise_split.json` | Recording IDs reserved for validation and future training |
| `per_song.csv` | One row per song/condition, scores, achieved levels, noise provenance, time |
| `baseline_summary.csv` | Per-condition means, sample SDs, medians, valid counts, paired statistics |
| `paired_from_clean.csv` | Each song's stress-minus-clean score changes |
| `baseline_heatmaps.png` | Mean SDR and SI-SDR over the gain/SNR grid |

Results checkpoint after each condition. Re-running skips completed rows.
Changing settings, data, model, code, or key package versions requires a new
output directory, preventing accidental mixing of incompatible scores.
The known fix for nonfinite Wiener output can resume the original pipeline's
finite scores with identical settings, inputs, weights, and versions; the
manifest records the previous pipeline hash and the reason for this migration.

If the notebook already imported the pipeline before updating its code, reload
it before re-running the evaluation cell:

```python
import importlib
import milestone_pipeline
milestone_pipeline = importlib.reload(milestone_pipeline)
run_evaluation = milestone_pipeline.run_evaluation
```

## Verify without downloading datasets

```bash
conda activate dl_project
python -m pytest -q
```

Tests use synthetic audio and tiny local archives. Real baseline numbers require
the actual datasets and pretrained checkpoint; no placeholder scores are reported.

Implementation references: [Open-Unmix](https://github.com/sigsep/open-unmix-pytorch),
[MUSDB split](https://github.com/sigsep/sigsep-mus-db/blob/master/musdb/configs/mus.yaml),
[museval](https://github.com/sigsep/sigsep-mus-eval),
[fast-bss-eval](https://fast-bss-eval.readthedocs.io/en/latest/).
