"""Identical mixture grids across models, with sharded, resumable evaluation."""

from dataclasses import asdict
import json
from pathlib import Path
import time

import pandas as pd
import torch
from tqdm.auto import tqdm

from final_config import MODELS, VARIANTS, atomic_json, digest_json
from final_data import dataset_fingerprint, load_full_song, split_songs
from final_training import resolve_device, runtime_details, _tensor_digest
from milestone_pipeline import (conditions, condition_id, estimate_vocals, load_separator,
    make_mixture, noise_for_song, score_vocals, split_noise, _atomic_csv, _sha256_file)


def freeze_selection(run_root, config):
    """Lock all four trained checkpoints before any official test evaluation."""
    run_root = Path(run_root)
    selection = {"config": asdict(config), "models": {}}
    reference = None
    for variant in VARIANTS:
        folder = run_root / variant
        status = json.loads((folder / "status.json").read_text())
        manifest = json.loads((folder / "manifest.json").read_text())
        if not status["complete"] or status["step"] != config.max_steps or manifest["config"] != asdict(config):
            raise ValueError(f"{variant} has not completed the matched training budget")
        checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        if checkpoint["manifest_sha256"] != digest_json(manifest) or checkpoint["step"] != status["best_step"]:
            raise ValueError(f"{variant} selected checkpoint does not match training provenance")
        common = {k: v for k, v in manifest.items() if k != "variant"}
        if reference is not None and common != reference:
            raise ValueError("Training configurations, source data, code, or initial weights differ across variants")
        reference = common
        selection["models"][variant] = {"checkpoint_sha256": _sha256_file(folder / "best.pt"),
                                       "best_step": checkpoint["step"],
                                       "validation_mse": checkpoint["validation_mse"],
                                       "training_manifest_sha256": digest_json(manifest)}
    destination = run_root / "selection.json"
    if destination.exists() and json.loads(destination.read_text()) != selection:
        raise ValueError("The selection is already frozen with different checkpoints. Use a separate experiment.")
    atomic_json(destination, selection)
    return selection


def model_separator(model_name, run_root, settings):
    separator = load_separator(settings)
    if model_name != "pretrained":
        folder = Path(run_root) / model_name
        state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        manifest = json.loads((folder / "manifest.json").read_text())
        if state["manifest_sha256"] != digest_json(manifest) or state["variant"] != model_name:
            raise ValueError("Checkpoint and training manifest do not match")
        separator.target_models["vocals"].load_state_dict(state["state_dict"], strict=True)
    separator.freeze()
    return separator


def validate_test_selection(run_root, config):
    selection_path = Path(run_root) / "selection.json"
    if not selection_path.exists():
        raise ValueError("Freeze all four checkpoint selections before test evaluation: run freeze")
    selection = json.loads(selection_path.read_text())
    if selection["config"] != asdict(config):
        raise ValueError("Frozen configuration differs from this evaluation")
    for variant in VARIANTS:
        if _sha256_file(Path(run_root) / variant / "best.pt") != selection["models"][variant]["checkpoint_sha256"]:
            raise ValueError(f"Frozen checkpoint changed: {variant}")
    return selection


def evaluate(hq_root, noise_root, run_root, output_root, config, model_name,
             split="valid", device="auto", shard_index=0, num_shards=1,
             max_conditions=None, separator_factory=None):
    if model_name not in MODELS or split not in ("valid", "test"):
        raise ValueError("Choose a known model and valid or test split")
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError("Invalid evaluation shard")
    if max_conditions is not None and max_conditions < 1:
        raise ValueError("max_conditions must be positive")
    device = resolve_device(device)
    settings = config.evaluation_settings(str(device))
    names = split_songs(hq_root, split)[shard_index::num_shards]
    if not names:
        raise ValueError("This shard contains no songs; reduce num_shards")
    selection = None
    if split == "test":
        selection = validate_test_selection(run_root, config)
    heldout, _ = split_noise(noise_root, settings)
    folder = Path(output_root) / split / model_name / f"shard-{shard_index:03d}-of-{num_shards:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint_sha = (_sha256_file(Path(run_root) / model_name / "best.pt")
                      if model_name != "pretrained" else "umxhq-vocals-b62c91ce")
    separator = (separator_factory or model_separator)(model_name, run_root, settings)
    root = Path(__file__).parent
    protocol = {"settings": asdict(settings), "split": split,
                "training_ranges": {"gain_min": config.vocal_gain_min_db, "gain_max": config.vocal_gain_max_db,
                                    "snr_min": config.noise_snr_min_db, "snr_max": config.noise_snr_max_db},
                "selection_sha256": digest_json(selection) if selection is not None else None,
                "noise_recordings": {p.relative_to(noise_root).as_posix(): _sha256_file(p) for p in heldout},
                "source_code": {name: _sha256_file(root / name) for name in
                                ("final_config.py", "final_data.py", "final_evaluation.py", "milestone_pipeline.py")},
                "metric_versions": runtime_details(device)["versions"]}
    manifest = {"protocol": protocol, "model": model_name, "checkpoint_sha256": checkpoint_sha,
                "weights_sha256": digest_json({name: _tensor_digest(value)
                                              for name, value in separator.state_dict().items()}),
                "songs": names, "shard_index": shard_index, "num_shards": num_shards,
                "source_sha256": dataset_fingerprint(hq_root, noise_root, {split: names}, [])}
    manifest = json.loads(json.dumps(manifest))
    manifest_path = folder / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Evaluation inputs, model, code, or protocol changed. Use a new output root.")
    atomic_json(manifest_path, manifest)
    atomic_json(folder / "runtime.json", runtime_details(device))
    csv_path = folder / "per_song.csv"
    rows = pd.read_csv(csv_path).to_dict("records") if csv_path.exists() else []
    completed = {(r["song"], r["condition"]) for r in rows}
    if len(completed) != len(rows):
        raise ValueError("Duplicate rows in saved evaluation shard")
    new_conditions = 0
    with tqdm(total=len(names) * len(conditions(settings)), initial=len(rows), desc=f"{split}/{model_name}") as progress:
        for name in names:
            if all((name, condition_id(g, s)) in completed for g, s in conditions(settings)):
                continue
            vocals, backing = load_full_song(hq_root, "test" if split == "test" else "train", name)
            noise, noise_metadata = noise_for_song(Path(noise_root), heldout, name, len(vocals), settings)
            for gain, snr in conditions(settings):
                label = condition_id(gain, snr)
                if (name, label) in completed:
                    continue
                started = time.perf_counter()
                mixture, target, levels = make_mixture(vocals, backing, noise, gain, snr)
                diagnostics = {}
                try:
                    estimate = estimate_vocals(mixture, separator, settings, diagnostics)
                    metrics = score_vocals(target, estimate, settings.sample_rate)
                except (ValueError, RuntimeError) as error:
                    raise RuntimeError(f"{model_name}/{name}/{label}: {error}") from error
                rows.append({"model": model_name, "split": split, "song": name, "condition": label,
                    "snr_label": "none" if snr is None else str(snr), **levels, **noise_metadata, **metrics,
                    "audio_seconds": len(vocals) / settings.sample_rate,
                    "elapsed_seconds": time.perf_counter() - started,
                    "float64_wiener_retry_starts_seconds": json.dumps(diagnostics["float64_wiener_retry_starts_seconds"])})
                _atomic_csv(pd.DataFrame(rows), csv_path)
                completed.add((name, label))
                progress.update(1)
                new_conditions += 1
                if max_conditions is not None and new_conditions >= max_conditions:
                    return pd.DataFrame(rows)
    return pd.DataFrame(rows)
