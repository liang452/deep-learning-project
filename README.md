# Open-Unmix vocal separation milestone

Pretrained UMXHQ validation baseline for CS 4644. This milestone is **inference
and scoring only**; fine-tuning comes later. Start with [milestone.ipynb](milestone.ipynb).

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
