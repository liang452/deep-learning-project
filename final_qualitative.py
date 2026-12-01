"""Save matched listening excerpts and spectrograms for selected successes/failures."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import stft
import soundfile as sf

from final_config import atomic_json
from final_data import load_full_song, split_songs
from final_evaluation import model_separator, validate_test_selection
from final_training import resolve_device
from milestone_pipeline import estimate_vocals, make_mixture, noise_for_song, split_noise


def export_examples(hq_root, noise_root, run_root, candidates_path, output_dir, config,
                    split="test", device="auto", limit=2):
    import matplotlib.pyplot as plt
    if limit < 1:
        raise ValueError("limit must be positive")
    if split == "test":
        validate_test_selection(run_root, config)
    settings = config.evaluation_settings(str(resolve_device(device)))
    candidates = pd.read_csv(candidates_path).drop_duplicates(["song", "condition"])
    # Include a failure and an improvement when available.
    candidates = candidates.groupby("example_type", sort=False).head(max(1, limit // 2)).head(limit)
    allowed = set(split_songs(hq_root, split))
    heldout, _ = split_noise(noise_root, settings)
    separators = {name: model_separator(name, run_root, settings) for name in ("control", "combined")}
    output_dir = Path(output_dir)
    for index, row in enumerate(candidates.itertuples()):
        if row.song not in allowed:
            raise ValueError(f"Listening candidate is outside {split}: {row.song}")
        vocals, backing = load_full_song(hq_root, "test" if split == "test" else "train", row.song)
        noise, metadata = noise_for_song(Path(noise_root), heldout, row.song, len(vocals), settings)
        snr = None if str(row.snr_label) == "none" else float(row.snr_label)
        mixture, reference, levels = make_mixture(vocals, backing, noise, row.gain_db, snr)
        audio = {"mixture": mixture, "reference": reference}
        for name, separator in separators.items():
            audio[name] = estimate_vocals(mixture, separator, settings)
        duration = min(10 * settings.sample_rate, len(reference))
        # Choose the strongest one-second vocal frame, then center a 10s excerpt.
        frame = settings.sample_rate
        energies = [np.mean(reference[i:i + frame].astype(float) ** 2) for i in range(0, len(reference), frame)]
        center = int(np.argmax(energies)) * frame + frame // 2
        start = max(0, min(len(reference) - duration, center - duration // 2))
        excerpts = {name: values[start:start + duration] for name, values in audio.items()}
        peak = max(float(np.max(np.abs(values))) for values in excerpts.values())
        playback_scale = min(1., .99 / max(peak, 1e-12))
        folder = output_dir / f"example-{index + 1:02d}-{row.example_type}"
        folder.mkdir(parents=True, exist_ok=True)
        for name, values in excerpts.items():
            sf.write(folder / f"{name}.wav", values * playback_scale, settings.sample_rate, subtype="FLOAT")
        atomic_json(folder / "metadata.json", {"song": row.song, "condition": row.condition,
            "split": split, "selection": row.example_type,
            "excerpt_start_seconds": start / settings.sample_rate,
            "excerpt_seconds": duration / settings.sample_rate, "shared_playback_scale": playback_scale,
            "gain_db": float(row.gain_db), "snr_db": snr, "noise": metadata,
            "note": "Ranked examples describe extremes, not average behavior"})
        fig, axes = plt.subplots(4, 1, figsize=(10, 8), constrained_layout=True)
        for axis, (name, values) in zip(axes, excerpts.items()):
            f, t, spectrum = stft(values.mean(axis=1), fs=settings.sample_rate, nperseg=1024, noverlap=768)
            image = axis.pcolormesh(t, f, 20 * np.log10(np.maximum(np.abs(spectrum), 1e-7)),
                                   shading="auto", vmin=-80, vmax=0, cmap="magma")
            axis.set(ylim=(0, 8000), ylabel=f"{name}\nHz")
        axes[-1].set_xlabel("Time within excerpt (s)")
        fig.colorbar(image, ax=axes, label="Magnitude (dB re amplitude 1)")
        fig.suptitle(f"{row.song}: {row.condition} ({row.example_type})")
        fig.savefig(folder / "spectrograms.png", dpi=180)
        plt.close(fig)
