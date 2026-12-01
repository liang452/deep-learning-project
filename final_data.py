"""Full MUSDB splits and stateless, reproducible training examples."""

from functools import lru_cache
import json
import math
from pathlib import Path, PurePosixPath
import zipfile

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
from torch.utils.data import Dataset

from data_setup import HQ_MD5, HQ_URL, download, extract_noise, MUSAN_URL, _write_member, validation_names
from final_config import atomic_json
from milestone_pipeline import make_mixture, power, split_noise, stable_seed, _sha256_file

STEMS = ("vocals", "bass", "drums", "other")


def split_songs(hq_root, split):
    """Require the standard 86/14/50 song split; never infer train from validation-only data."""
    if split not in ("train", "valid", "test"):
        raise ValueError(f"Unknown split: {split}")
    subset = "test" if split == "test" else "train"
    folder = Path(hq_root) / subset
    present = sorted(p.name for p in folder.iterdir() if p.is_dir()) if folder.exists() else []
    valid = set(validation_names())
    names = ([name for name in present if name not in valid] if split == "train" else
             sorted(valid) if split == "valid" else present)
    expected = {"train": 86, "valid": 14, "test": 50}[split]
    if len(names) != expected:
        raise ValueError(f"Expected {expected} {split} songs, found {len(names)}. "
                         "Run the full-project prepare command; milestone data contains only validation songs.")
    for name in names:
        for stem in STEMS:
            if not (folder / name / f"{stem}.wav").is_file():
                raise FileNotFoundError(folder / name / f"{stem}.wav")
    return names


def extract_full_hq(archive, root):
    """Extract only the expected WAV paths, supporting an optional archive root folder."""
    root = Path(root)
    count = 0
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            parts = PurePosixPath(member.filename).parts
            for index, part in enumerate(parts):
                tail = parts[index:]
                if (part in ("train", "test") and len(tail) == 3 and ".." not in parts
                        and tail[2] in {f"{s}.wav" for s in STEMS + ("mixture",)}):
                    destination = root.joinpath(*tail)
                    if not destination.exists() or destination.stat().st_size != member.file_size:
                        _write_member(zipped.open(member), destination)
                    count += 1
                    break
    if not count:
        raise ValueError("No MUSDB WAV files found in archive")


def prepare_full_data(data_root, allow_download=False, keep_archives=False):
    data_root = Path(data_root)
    hq, noise = data_root / "musdb18-hq", data_root / "musan/noise"
    try:
        splits = {split: split_songs(hq, split) for split in ("train", "valid", "test")}
    except (ValueError, FileNotFoundError):
        if not allow_download:
            raise FileNotFoundError("Full MUSDB18-HQ data is missing. Run prepare --download on PACE scratch.") from None
        archive = download(HQ_URL, data_root / "archives/musdb18hq.zip", md5=HQ_MD5)
        extract_full_hq(archive, hq)
        splits = {split: split_songs(hq, split) for split in ("train", "valid", "test")}
        if not keep_archives:
            archive.unlink()
    if not (noise / ".extraction_complete").exists() and not list(noise.rglob("*.wav")):
        if not allow_download:
            raise FileNotFoundError("MUSAN noise is missing. Run prepare --download.")
        archive = download(MUSAN_URL, data_root / "archives/musan.tar.gz")
        extract_noise(archive, noise)
        (noise / ".extraction_complete").touch()
        if not keep_archives:
            archive.unlink()
    atomic_json(data_root / "song_splits.json", splits)
    return hq, noise, splits


def dataset_fingerprint(hq_root, noise_root, splits, noise_paths):
    """Content fingerprints independent of machine-specific paths."""
    records = {}
    for split, names in splits.items():
        subset = "test" if split == "test" else "train"
        for name in names:
            for stem in STEMS:
                key = f"{subset}/{name}/{stem}.wav"
                records[key] = _sha256_file(Path(hq_root) / key)
    for path in noise_paths:
        records[f"noise/{Path(path).relative_to(noise_root).as_posix()}"] = _sha256_file(path)
    return records


@lru_cache(maxsize=512)
def audio_info(path):
    info = sf.info(path)
    if info.samplerate != 44100 or info.channels != 2:
        raise ValueError(f"Expected 44.1 kHz stereo MUSDB audio: {path}")
    return info.frames


def read_stem(root, subset, name, stem, start=0, frames=-1):
    path = Path(root) / subset / name / f"{stem}.wav"
    audio_info(str(path))
    audio, _ = sf.read(path, start=int(start), frames=int(frames), dtype="float32", always_2d=True)
    if frames > 0 and len(audio) < frames:
        audio = np.pad(audio, ((0, frames - len(audio)), (0, 0)))
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError(f"Empty or nonfinite stem: {path}")
    return audio


def load_full_song(root, subset, name):
    stems = [read_stem(root, subset, name, stem) for stem in STEMS]
    if len({audio.shape for audio in stems}) != 1:
        raise ValueError(f"Unaligned stems: {name}")
    return stems[0], sum(stems[1:])


@lru_cache(maxsize=8)
def _resampled_noise(path, rate):
    audio, source_rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1, keepdims=True)
    if source_rate != rate:
        divisor = math.gcd(source_rate, rate)
        audio = resample_poly(audio, rate // divisor, source_rate // divisor).astype(np.float32)
    if not len(audio) or not np.isfinite(audio).all() or power(audio) <= 1e-20:
        raise ValueError(f"Invalid MUSAN noise: {path}")
    return audio


def noise_excerpt(path, frames, rate, rng):
    audio = _resampled_noise(str(path), rate)
    offset = int(rng.integers(max(1, len(audio) - frames + 1))) if len(audio) >= frames else int(rng.integers(len(audio)))
    noise = np.repeat(audio[(np.arange(frames) + offset) % len(audio)], 2, axis=1)
    return noise, offset / rate


class TrainingClips(Dataset):
    """Sample i has fixed base stems across variants; treatment randomness is separate.

    This allows worker-count-independent samples and exact continuation by sample
    index. Common source gain, channel swaps, and random remixing mirror the UMX
    recipe. Extra vocal attenuation and noise are independent Bernoulli treatments.
    """
    def __init__(self, hq_root, noise_root, config, variant):
        from final_config import VARIANTS
        if variant not in VARIANTS:
            raise ValueError(f"Unknown training variant: {variant}")
        self.root, self.noise_root = Path(hq_root), Path(noise_root)
        self.config, self.variant = config, variant
        self.names = split_songs(hq_root, "train")
        self.heldout_noise, self.training_noise = split_noise(noise_root, config.evaluation_settings())
        self.frames = round(config.clip_seconds * config.sample_rate)

    def __len__(self):
        return self.config.max_steps * self.config.batch_size

    def example(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        cfg = self.config
        base = np.random.default_rng(stable_seed(cfg.seed, f"train-base:{index}"))
        chosen = [self.names[int(base.integers(len(self.names)))]]
        if cfg.random_source_remix:
            chosen += [self.names[int(base.integers(len(self.names)))] for _ in range(3)]
        else:
            chosen *= 4
        stems = []
        # Without remixing, all sources share a crop position and remain aligned.
        common_offset = None
        for name, stem in zip(chosen, STEMS):
            length = audio_info(str(self.root / "train" / name / f"{stem}.wav"))
            if cfg.random_source_remix or common_offset is None:
                offset = int(base.integers(max(1, length - self.frames + 1)))
                common_offset = offset
            else:
                offset = common_offset
            audio = read_stem(self.root, "train", name, stem, offset, self.frames)
            audio *= float(base.uniform(cfg.source_gain_min, cfg.source_gain_max))
            if base.random() < cfg.channel_swap_probability:
                audio = audio[:, ::-1].copy()
            stems.append(audio)
        vocal_rng = np.random.default_rng(stable_seed(cfg.seed, f"vocal-treatment:{index}"))
        noise_rng = np.random.default_rng(stable_seed(cfg.seed, f"noise-treatment:{index}"))
        vocal_active = vocal_rng.random() < cfg.augmentation_probability and self.variant in ("vocal", "combined")
        noise_active = noise_rng.random() < cfg.augmentation_probability and self.variant in ("noise", "combined")
        gain = float(vocal_rng.uniform(cfg.vocal_gain_min_db, cfg.vocal_gain_max_db)) if vocal_active else 0.0
        snr = float(noise_rng.uniform(cfg.noise_snr_min_db, cfg.noise_snr_max_db)) if noise_active else None
        noise = np.zeros_like(stems[0])
        noise_id = None
        if noise_active:
            path = self.training_noise[int(noise_rng.integers(len(self.training_noise)))]
            noise, _ = noise_excerpt(path, self.frames, cfg.sample_rate, noise_rng)
            noise_id = path.relative_to(self.noise_root).as_posix()
        music = sum(stems[1:]) + stems[0] * 10 ** (gain / 20)
        # A fully silent music clip has no defined SNR. Keep the silent pair,
        # explicitly record that the noise treatment was inapplicable.
        if power(music) <= 1e-20:
            snr, noise_active = None, False
        mixture, target, _ = make_mixture(stems[0], sum(stems[1:]), noise, gain, snr)
        return mixture, target, {"gain_db": gain, "snr_db": snr, "noise_id": noise_id,
                                 "vocal_active": vocal_active, "noise_active": noise_active}

    def __getitem__(self, index):
        mixture, target, _ = self.example(index)
        return torch.from_numpy(mixture.T.copy()), torch.from_numpy(target.T.copy())


class ValidationClips(Dataset):
    """Identical in-range validation panel for every model, without source remixing."""
    def __init__(self, hq_root, noise_root, config):
        self.root, self.noise_root, self.config = Path(hq_root), Path(noise_root), config
        self.names = split_songs(hq_root, "valid")
        self.noise, _ = split_noise(noise_root, config.evaluation_settings())
        self.frames = round(config.clip_seconds * config.sample_rate)
        self.conditions = ((0, None), (config.validation_gain_db, None),
                           (0, config.validation_snr_db), (config.validation_gain_db, config.validation_snr_db))

    def __len__(self):
        return len(self.names) * self.config.validation_clips_per_song * len(self.conditions)

    def __getitem__(self, index):
        condition = self.conditions[index % len(self.conditions)]
        item = index // len(self.conditions)
        name = self.names[item // self.config.validation_clips_per_song]
        clip = item % self.config.validation_clips_per_song
        length = audio_info(str(self.root / "train" / name / "vocals.wav"))
        fraction = (clip + 1) / (self.config.validation_clips_per_song + 1)
        start = round(max(0, length - self.frames) * fraction)
        stems = [read_stem(self.root, "train", name, stem, start, self.frames) for stem in STEMS]
        rng = np.random.default_rng(stable_seed(self.config.seed, f"selection:{name}:{clip}"))
        path = self.noise[int(rng.integers(len(self.noise)))]
        noise, _ = noise_excerpt(path, self.frames, self.config.sample_rate, rng)
        snr = condition[1] if power(sum(stems)) > 1e-20 else None
        mixture, target, _ = make_mixture(stems[0], sum(stems[1:]), noise, condition[0], snr)
        return torch.from_numpy(mixture.T.copy()), torch.from_numpy(target.T.copy())
