"""Reproducible, inference-only UMXHQ validation pipeline used by the notebook."""

from __future__ import annotations

import hashlib
import importlib.metadata
import itertools
import json
import math
import platform
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from tqdm.auto import tqdm

from data_setup import validation_names


# The retry changes only chunks that previously returned invalid audio. Existing
# finite scores from this exact pipeline can therefore be retained on resume.
_LEGACY_FINITE_PIPELINE_SHA256 = "092d6b22a32d4ce879048fb82daa56d8ed6735377f0b83f44ac388c2a783ac5f"
_INFERENCE_NUMERICS = "float32_with_float64_wiener_retry_v1"


@dataclass(frozen=True)
class Settings:
    seed: int = 4644
    sample_rate: int = 44100
    gains_db: tuple = (0, -3, -6, -9, -12, -18)
    snrs_db: tuple = (None, 20, 15, 10, 5, 0)
    # CPU is deliberate: MPS complex-valued Wiener filtering is not assumed supported.
    device: str = "cpu"
    chunk_seconds: float = 20.0
    context_seconds: float = 1.0
    start_seconds: float = 0.0
    duration_seconds: float | None = None  # None scores complete songs.
    noise_holdout_fraction: float = 0.2


def power(audio):
    return float(np.mean(np.square(np.asarray(audio, dtype=np.float64))))


def stable_seed(seed, label):
    return int.from_bytes(hashlib.sha256(f"{seed}:{label}".encode()).digest()[:8], "big")


def condition_id(gain_db, snr_db):
    return f"gain{gain_db:g}_snr{'none' if snr_db is None else f'{snr_db:g}'}"


def conditions(settings):
    return list(itertools.product(settings.gains_db, settings.snrs_db))


def load_song(root, name, settings):
    if name not in validation_names():
        raise ValueError("Milestone evaluation is restricted to the predefined validation songs")
    stems = {}
    for stem in ("vocals", "bass", "drums", "other"):
        path = Path(root) / "train" / name / f"{stem}.wav"
        info = sf.info(path)
        if info.samplerate != settings.sample_rate or info.channels != 2:
            raise ValueError(f"Expected stereo {settings.sample_rate} Hz: {path}")
        start = round(settings.start_seconds * settings.sample_rate)
        frames = -1 if settings.duration_seconds is None else round(settings.duration_seconds * settings.sample_rate)
        audio, _ = sf.read(path, start=start, frames=frames, dtype="float32", always_2d=True)
        stems[stem] = audio
    if len({x.shape for x in stems.values()}) != 1 or not stems["vocals"].size:
        raise ValueError(f"Empty or unaligned stems for {name}")
    if not all(np.isfinite(x).all() for x in stems.values()):
        raise ValueError(f"Nonfinite audio in {name}")
    return stems["vocals"], stems["bass"] + stems["drums"] + stems["other"]


def split_noise(root, settings):
    """Fixed recording-level split; future training must exclude held-out paths."""
    root = Path(root)
    paths = sorted(root.rglob("*.wav"))
    if len(paths) < 2:
        raise ValueError(f"Need at least two MUSAN noise recordings under {root}")
    ranked = sorted(paths, key=lambda p: stable_seed(settings.seed, p.relative_to(root).as_posix()))
    count = min(len(paths) - 1, max(1, math.ceil(len(paths) * settings.noise_holdout_fraction)))
    return sorted(ranked[:count]), sorted(ranked[count:])


def noise_for_song(root, heldout, name, frames, settings):
    rng = np.random.default_rng(stable_seed(settings.seed, name))
    path = heldout[int(rng.integers(len(heldout)))]
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if audio.shape[1] > 1:
        audio = audio.mean(axis=1, keepdims=True)
    if rate != settings.sample_rate:
        divisor = math.gcd(rate, settings.sample_rate)
        audio = resample_poly(audio, settings.sample_rate // divisor, rate // divisor).astype(np.float32)
    if not len(audio) or power(audio) <= 1e-20:
        raise ValueError(f"Noise recording is empty or silent: {path}")
    # Deterministic circular offset; short noise is repeated, never silently padded.
    offset = int(rng.integers(max(1, len(audio) - frames + 1))) if len(audio) >= frames else int(rng.integers(len(audio)))
    excerpt = audio[(np.arange(frames) + offset) % len(audio)]
    excerpt = np.repeat(excerpt, 2, axis=1)
    return excerpt, {
        "noise_id": path.relative_to(root).as_posix(),
        "noise_offset_seconds": offset / settings.sample_rate,
        "noise_repeated": bool(frames > len(audio)),
    }


def make_mixture(vocals, accompaniment, noise, gain_db, snr_db):
    """Apply gain first, then music-to-noise SNR, then shared peak rescaling."""
    if vocals.shape != accompaniment.shape or vocals.shape != noise.shape:
        raise ValueError("Mixture inputs must have matching [samples, stereo] shapes")
    gain = 10.0 ** (gain_db / 20.0)
    target = vocals * gain
    music = accompaniment + target
    noise_scale = 0.0
    if snr_db is not None:
        if power(noise) <= 1e-20 or power(music) <= 1e-20:
            raise ValueError("Cannot set SNR with silent noise or music")
        noise_scale = math.sqrt(power(music) / (power(noise) * 10 ** (snr_db / 10)))
    added_noise = noise * noise_scale
    mixture = music + added_noise
    shared_scale = min(1.0, 0.99 / max(float(np.max(np.abs(mixture))), 1e-12))
    achieved_gain = 10 * math.log10(power(target) / power(vocals)) if power(vocals) > 1e-20 else None
    achieved_snr = 10 * math.log10(power(music) / power(added_noise)) if snr_db is not None else None
    return (mixture * shared_scale).astype(np.float32), (target * shared_scale).astype(np.float32), {
        "gain_db": gain_db, "snr_db": snr_db,
        "achieved_gain_db_before_peak_scale": achieved_gain,
        "achieved_snr_db": achieved_snr,
        "shared_peak_scale": shared_scale,
        "noise_scale_before_peak_scale": noise_scale,
    }


def load_separator(settings):
    from openunmix import utils

    separator = utils.load_separator(
        model_str_or_path="umxhq", targets=["vocals"], pretrained=True,
        residual=True, niter=1, wiener_win_len=300, device=settings.device,
    )
    separator.freeze()
    separator.eval()
    return separator


def _retry_float64_wiener(audio, separator, settings):
    """Repeat a failed chunk with float32 UMXHQ and float64 stereo filtering.

    Mirrors Open-Unmix 1.3.0's Separator.forward reconstruction. Model weights,
    predicted magnitudes, Wiener iterations/window, and ISTFT remain unchanged;
    only the Wiener calculation uses double precision, as upstream recommends.
    No package monkey-patching or replacement of invalid samples is used.
    """
    import torch
    from openunmix import utils
    from openunmix.filtering import wiener

    audio = utils.preprocess(audio.to(settings.device), settings.sample_rate, separator.sample_rate)
    mix_stft = separator.stft(audio)
    magnitude = separator.complexnorm(mix_stft)
    spectra = torch.stack([model(magnitude.detach().clone())
                           for model in separator.target_models.values()], dim=-1)
    if not torch.isfinite(spectra).all():
        raise ValueError("UMXHQ predicted nonfinite magnitudes before Wiener filtering")
    spectra = spectra.permute(0, 3, 2, 1, 4)
    mix_stft = mix_stft.permute(0, 3, 2, 1, 4)
    sources = separator.nb_targets + int(separator.residual)
    filtered = torch.empty(mix_stft.shape + (sources,), dtype=audio.dtype, device=audio.device)
    frames = spectra.shape[1]
    window = separator.wiener_win_len or frames
    for sample in range(audio.shape[0]):
        for start in range(0, frames, window):
            stop = min(start + window, frames)
            filtered[sample, start:stop] = wiener(
                spectra[sample, start:stop].double(), mix_stft[sample, start:stop].double(),
                separator.niter, softmask=separator.softmask, residual=separator.residual,
            ).to(audio.dtype)
    estimates = separator.istft(filtered.permute(0, 5, 3, 2, 1, 4).contiguous(), length=audio.shape[2])
    vocal_index = list(separator.target_models).index("vocals")
    return estimates[0, vocal_index].detach().cpu().numpy().T


def estimate_vocals(mixture, separator, settings, diagnostics=None):
    """20-second output blocks with one-second context, trimmed and concatenated.

    This bounds peak memory on a MacBook Air. It changes full-track BiLSTM
    context; keep this protocol fixed across every future model comparison.
    """
    import torch
    from openunmix.predict import separate

    if not np.isfinite(mixture).all():
        raise ValueError("Inference input contains nonfinite audio")
    if diagnostics is not None:
        diagnostics["float64_wiener_retry_starts_seconds"] = []
    block = round(settings.chunk_seconds * settings.sample_rate)
    context = round(settings.context_seconds * settings.sample_rate)
    if block < 4096 or context < 0:
        raise ValueError("Choose a positive chunk size and nonnegative context")
    output = np.empty_like(mixture)
    with torch.inference_mode():
        for start in range(0, len(mixture), block):
            stop = min(start + block, len(mixture))
            left, right = max(0, start - context), min(len(mixture), stop + context)
            audio = torch.from_numpy(mixture[left:right].T.copy())
            result = separate(audio, rate=settings.sample_rate, separator=separator, device=settings.device)
            estimate = result["vocals"][0].detach().cpu().numpy().T
            if len(estimate) < right - left:
                raise ValueError("Separator returned fewer samples than supplied")
            core = estimate[start - left:stop - left]
            if not np.isfinite(core).all():
                seconds = start / settings.sample_rate
                warnings.warn(f"Nonfinite UMXHQ audio at {seconds:g}s; retrying this chunk "
                              "with float64 Wiener filtering.", RuntimeWarning, stacklevel=2)
                estimate = _retry_float64_wiener(audio, separator, settings)
                if len(estimate) < right - left:
                    raise ValueError("Separator returned fewer samples than supplied on retry")
                core = estimate[start - left:stop - left]
                if not np.isfinite(core).all():
                    raise ValueError(f"Model returned nonfinite audio at {seconds:g}s "
                                     "even after float64 Wiener filtering")
                if diagnostics is not None:
                    diagnostics["float64_wiener_retry_starts_seconds"].append(seconds)
            output[start:stop] = core
    if not np.isfinite(output).all():
        raise ValueError("Model returned nonfinite audio")
    return output


def score_vocals(reference, estimate, sample_rate=44100):
    """Stereo BSS Eval v4 SDR and whole-track, joint-stereo SI-SDR.

    SDR: single vocal source image, global 512-tap filters, 1s windows/hop,
    median over finite windows. SI-SDR: remove each channel's DC, concatenate
    channels and fit one shared scale with fast_bss_eval (clamp +/-100 dB).
    Undefined silent references/estimates remain visible with missing scores.
    """
    import fast_bss_eval
    from museval.metrics import bss_eval

    if reference.shape != estimate.shape:
        raise ValueError("Scores require exactly aligned reference and estimate")
    if not np.isfinite(reference).all() or not np.isfinite(estimate).all():
        raise ValueError("Scores require finite waveforms")
    empty = {"sdr_db": np.nan, "si_sdr_db": np.nan, "sdr_windows_valid": 0, "sdr_windows_total": 0}
    if power(reference) <= 1e-20:
        return {**empty, "status": "silent_reference"}
    if power(estimate) <= 1e-20:
        return {**empty, "status": "silent_estimate"}
    ref, est = reference.astype(np.float64), estimate.astype(np.float64)
    sdr, *_ = bss_eval(ref[None], est[None], window=sample_rate, hop=sample_rate,
                       filters_len=512, framewise_filters=False, compute_permutation=False)
    valid = np.isfinite(sdr[0])
    ref_flat = (ref - ref.mean(axis=0)).T.reshape(1, -1)
    est_flat = (est - est.mean(axis=0)).T.reshape(1, -1)
    si_sdr = float(fast_bss_eval.si_sdr(ref_flat, est_flat, clamp_db=100.0)[0])
    return {"sdr_db": float(np.median(sdr[0][valid])) if valid.any() else np.nan,
            "si_sdr_db": si_sdr, "sdr_windows_valid": int(valid.sum()),
            "sdr_windows_total": len(valid), "status": "ok" if valid.any() else "no_valid_sdr_windows"}


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _atomic_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _validate_resume_manifest(existing, current):
    """Allow the known finite-output-compatible fix, retaining full provenance."""
    if existing == current:
        return current
    history = existing.get("pipeline_history", [])
    if {**current, "pipeline_history": history} == existing:
        return existing
    excluded = {"pipeline_sha256", "pipeline_history", "inference_numerics"}
    same_experiment = ({k: v for k, v in existing.items() if k not in excluded}
                       == {k: v for k, v in current.items() if k not in excluded})
    if (same_experiment and existing.get("pipeline_sha256") == _LEGACY_FINITE_PIPELINE_SHA256
            and "inference_numerics" not in existing):
        return {**current, "pipeline_history": history + [{
            "pipeline_sha256": existing["pipeline_sha256"],
            "reason": "Preserved finite scores; added float64 Wiener retry only for nonfinite chunks",
        }]}
    raise ValueError("Run settings, inputs, model, or versions changed. Choose a new OUTPUT_DIR.")


def run_evaluation(hq_root, noise_root, output_dir, settings, separator, names=None):
    """Checkpoint after each song/condition; reject incompatible resumes."""
    names = sorted(validation_names() if names is None else names)
    if not names or len(set(names)) != len(names) or not set(names) <= set(validation_names()):
        raise ValueError("Select distinct songs from the standard validation split")
    if 0 not in settings.gains_db or None not in settings.snrs_db:
        raise ValueError("Include the clean condition for paired comparisons")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    heldout, training_noise = split_noise(noise_root, settings)
    noise_split = {"validation": [p.relative_to(noise_root).as_posix() for p in heldout],
                   "training": [p.relative_to(noise_root).as_posix() for p in training_noise]}
    versions = {name: importlib.metadata.version(name) for name in
                ("torch", "torchaudio", "openunmix", "musdb", "museval", "fast-bss-eval", "numpy", "scipy", "pandas", "soundfile")}
    # Hash inputs and code to prevent silently mixing incompatible cached scores.
    sources = {}
    for name in tqdm(names, desc="Fingerprint stems"):
        for stem in ("vocals", "bass", "drums", "other"):
            relative = f"train/{name}/{stem}.wav"
            sources[relative] = _sha256_file(Path(hq_root) / relative)
    for path in heldout:
        sources[f"noise/{path.relative_to(noise_root).as_posix()}"] = _sha256_file(path)
    weights = hashlib.sha256()
    for key, value in sorted(separator.state_dict().items()):
        weights.update(key.encode())
        weights.update(value.detach().cpu().numpy().tobytes())
    manifest = {"settings": asdict(settings), "songs": names, "noise_split": noise_split,
                "source_sha256": sources, "versions": versions,
                "python": platform.python_version(), "checkpoint": "umxhq/vocals-b62c91ce.pth",
                "weights_sha256": weights.hexdigest(),
                "pipeline_sha256": _sha256_file(__file__),
                "inference_numerics": _INFERENCE_NUMERICS,
                "clean_definition": "vocals + bass + drums + other; shared peak scale"}
    normalized = json.loads(json.dumps(manifest))
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        normalized = _validate_resume_manifest(json.loads(manifest_path.read_text()), normalized)
    manifest_temporary = manifest_path.with_suffix(".tmp")
    manifest_temporary.write_text(json.dumps(normalized, indent=2) + "\n")
    manifest_temporary.replace(manifest_path)
    (output_dir / "noise_split.json").write_text(json.dumps(noise_split, indent=2) + "\n")
    result_path = output_dir / "per_song.csv"
    rows = pd.read_csv(result_path).to_dict("records") if result_path.exists() else []
    completed = {(row["song"], row["condition"]) for row in rows}
    grid = conditions(settings)
    with tqdm(total=len(names) * len(grid), initial=len(completed), desc="Song / condition") as progress:
        for name in names:
            if all((name, condition_id(g, s)) in completed for g, s in grid):
                continue
            vocals, accompaniment = load_song(hq_root, name, settings)
            noise, noise_metadata = noise_for_song(noise_root, heldout, name, len(vocals), settings)
            for gain, snr in grid:
                label = condition_id(gain, snr)
                if (name, label) in completed:
                    continue
                started = time.perf_counter()
                mixture, reference, levels = make_mixture(vocals, accompaniment, noise, gain, snr)
                diagnostics = {}
                try:
                    estimate = estimate_vocals(mixture, separator, settings, diagnostics=diagnostics)
                except ValueError as error:
                    raise ValueError(f"{name}, {label}: {error}") from error
                metrics = score_vocals(reference, estimate, settings.sample_rate)
                rows.append({"song": name, "condition": label, "snr_label": "none" if snr is None else str(snr),
                             **levels, **noise_metadata, **metrics,
                             "float64_wiener_retry_starts_seconds": json.dumps(
                                 diagnostics.get("float64_wiener_retry_starts_seconds", [])),
                             "audio_seconds": len(vocals) / settings.sample_rate,
                             "elapsed_seconds": time.perf_counter() - started})
                _atomic_csv(pd.DataFrame(rows), result_path)
                completed.add((name, label))
                progress.update(1)
    return pd.DataFrame(rows)


def summarize(results, output_dir):
    """Song-level averages/variability and matched stress-minus-clean differences."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if results.duplicated(["song", "condition"]).any():
        raise ValueError("Duplicate song/condition results")
    clean = results[results["condition"] == condition_id(0, None)]
    paired = results.merge(clean[["song", "sdr_db", "si_sdr_db"]], on="song", suffixes=("", "_clean"),
                           how="left", validate="many_to_one")
    for metric in ("sdr_db", "si_sdr_db"):
        paired[f"delta_{metric}"] = paired[metric] - paired[f"{metric}_clean"]
    summaries = []
    for label, group in paired.groupby("condition", sort=False):
        first = group.iloc[0]
        row = {"condition": label, "gain_db": first["gain_db"], "snr_label": str(first["snr_label"]),
               "n_rows": len(group), "n_ok": int((group["status"] == "ok").sum())}
        for metric in ("sdr_db", "si_sdr_db"):
            values = group[metric].replace([np.inf, -np.inf], np.nan).dropna()
            delta = group[f"delta_{metric}"].replace([np.inf, -np.inf], np.nan).dropna()
            row.update({f"{metric}_n": len(values), f"{metric}_mean": values.mean(),
                        f"{metric}_std": values.std(ddof=1), f"{metric}_median": values.median(),
                        f"delta_{metric}_n": len(delta), f"delta_{metric}_mean": delta.mean(),
                        f"delta_{metric}_std": delta.std(ddof=1), f"delta_{metric}_median": delta.median(),
                        f"delta_{metric}_q25": delta.quantile(.25), f"delta_{metric}_q75": delta.quantile(.75),
                        f"delta_{metric}_fraction_positive": (delta > 0).mean() if len(delta) else np.nan})
        summaries.append(row)
    summary = pd.DataFrame(summaries)
    _atomic_csv(paired, output_dir / "paired_from_clean.csv")
    _atomic_csv(summary, output_dir / "baseline_summary.csv")
    return summary, paired


def plot_heatmaps(summary, settings, output_dir):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for axis, metric, title in zip(axes, ("sdr_db", "si_sdr_db"), ("Vocal SDR", "Vocal SI-SDR")):
        table = summary.assign(snr_label=summary.snr_label.astype(str)).pivot(
            index="gain_db", columns="snr_label", values=f"{metric}_mean")
        labels = ["none" if s is None else str(s) for s in settings.snrs_db]
        table = table.reindex(index=settings.gains_db, columns=labels)
        matrix = table.to_numpy(dtype=float)
        im = axis.imshow(np.ma.masked_invalid(matrix), aspect="auto", cmap="viridis")
        axis.set(xticks=range(len(labels)), xticklabels=labels,
                 yticks=range(len(settings.gains_db)), yticklabels=settings.gains_db,
                 xlabel="Music-to-noise SNR (dB; none = no noise)", ylabel="Vocal gain (dB)", title=title)
        for i, j in np.ndindex(matrix.shape):
            if np.isfinite(matrix[i, j]):
                axis.text(j, i, f"{matrix[i, j]:.1f}", ha="center", va="center", color="white",
                          bbox={"facecolor": "black", "alpha": .35, "edgecolor": "none", "pad": 1})
        fig.colorbar(im, ax=axis, label="Mean per-song score (dB)")
    path = Path(output_dir) / "baseline_heatmaps.png"
    fig.savefig(path, dpi=180)
    return fig
