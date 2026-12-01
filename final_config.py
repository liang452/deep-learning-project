"""Shared, explicit configuration for the final-project experiments."""

from dataclasses import asdict, dataclass, fields
import hashlib
import json
from pathlib import Path

from milestone_pipeline import Settings

VARIANTS = ("control", "vocal", "noise", "combined")
MODELS = ("pretrained",) + VARIANTS


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 4644
    sample_rate: int = 44100
    clip_seconds: float = 6.0
    batch_size: int = 8
    max_steps: int = 4000
    learning_rate: float = 0.0001
    weight_decay: float = 0.00001
    final_lr_fraction: float = 0.1
    gradient_clip_norm: float = 5.0
    validate_every: int = 250
    checkpoint_every: int = 100
    validation_clips_per_song: int = 2
    validation_gain_db: float = -9.0
    validation_snr_db: float = 10.0
    augmentation_probability: float = 0.5
    vocal_gain_min_db: float = -12.0
    vocal_gain_max_db: float = -3.0
    noise_snr_min_db: float = 5.0
    noise_snr_max_db: float = 20.0
    source_gain_min: float = 0.25
    source_gain_max: float = 1.25
    channel_swap_probability: float = 0.5
    random_source_remix: bool = True
    noise_holdout_fraction: float = 0.2
    num_workers: int = 2

    def __post_init__(self):
        if self.sample_rate != 44100:
            raise ValueError("UMXHQ requires 44100 Hz")
        if self.clip_seconds * self.sample_rate <= 4096:
            raise ValueError("Training clips must exceed the 4096-sample FFT window")
        for name in ("batch_size", "max_steps", "validate_every", "checkpoint_every", "validation_clips_per_song"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.gradient_clip_norm <= 0:
            raise ValueError("Invalid optimizer settings")
        if not 0 < self.final_lr_fraction <= 1 or self.num_workers < 0:
            raise ValueError("Invalid schedule or worker count")
        for name in ("augmentation_probability", "channel_swap_probability"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between zero and one")
        if not 0 < self.noise_holdout_fraction < 1:
            raise ValueError("Noise holdout must lie strictly between zero and one")
        if not self.source_gain_max >= self.source_gain_min > 0:
            raise ValueError("Invalid common source gains")
        if self.vocal_gain_min_db > self.vocal_gain_max_db or self.noise_snr_min_db > self.noise_snr_max_db:
            raise ValueError("Invalid augmentation ranges")
        if not self.vocal_gain_min_db <= self.validation_gain_db <= self.vocal_gain_max_db:
            raise ValueError("Validation gain must stay within the training range")
        if not self.noise_snr_min_db <= self.validation_snr_db <= self.noise_snr_max_db:
            raise ValueError("Validation SNR must stay within the training range")

    def evaluation_settings(self, device="cpu"):
        return Settings(seed=self.seed, sample_rate=self.sample_rate, device=device,
                        noise_holdout_fraction=self.noise_holdout_fraction)


def load_config(path="configs/final.json"):
    values = json.loads(Path(path).read_text())
    unknown = set(values) - {field.name for field in fields(TrainConfig)}
    if unknown:
        raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
    return TrainConfig(**values)


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def config_dict(config):
    return asdict(config)
