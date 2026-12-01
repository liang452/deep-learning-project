from dataclasses import asdict
import json

import pandas as pd
import pytest

from final_analysis import collect_results, condition_range
from final_config import atomic_json
from milestone_pipeline import Settings


def fixture_shard(root, model="pretrained", shard="shard-000-of-001"):
    folder = root / "valid" / model / shard
    folder.mkdir(parents=True)
    pd.DataFrame([{"model": model, "split": "valid", "song": "song-a", "condition": "gain0_snrnone",
                   "gain_db": 0, "snr_label": "none", "sdr_db": 2., "si_sdr_db": 1., "status": "ok"}]).to_csv(folder / "per_song.csv", index=False)
    manifest = {"model": model, "checkpoint_sha256": f"checkpoint-{model}", "weights_sha256": f"weights-{model}",
                "source_sha256": {"train/song-a/vocals.wav": "same"},
                "protocol": {"settings": asdict(Settings()), "split": "valid",
                             "training_ranges": {"gain_min": -12, "gain_max": -3, "snr_min": 5, "snr_max": 20}}}
    atomic_json(folder / "manifest.json", manifest)
    return folder, manifest


def test_incomplete_analysis_is_explicit_and_counts_remain_visible(tmp_path):
    fixture_shard(tmp_path)
    with pytest.raises(ValueError, match="incomplete"):
        collect_results(tmp_path, "valid")
    rows, coverage, settings, ranges = collect_results(tmp_path, "valid", allow_partial=True)
    assert len(rows) == 1 and not coverage.complete.any()
    assert coverage[coverage.model == "pretrained"].iloc[0].ok_rows == 1


def test_analysis_rejects_mixed_protocols_and_changed_source_files(tmp_path):
    fixture_shard(tmp_path)
    folder, manifest = fixture_shard(tmp_path, "control")
    manifest["protocol"]["settings"]["seed"] = 100
    atomic_json(folder / "manifest.json", manifest)
    with pytest.raises(ValueError, match="incompatible"):
        collect_results(tmp_path, "valid", allow_partial=True)
    manifest["protocol"]["settings"]["seed"] = 4644
    manifest["source_sha256"]["train/song-a/vocals.wav"] = "different"
    atomic_json(folder / "manifest.json", manifest)
    with pytest.raises(ValueError, match="Input audio changed"):
        collect_results(tmp_path, "valid", allow_partial=True)


def test_analysis_rejects_duplicates_and_model_checkpoint_changes(tmp_path):
    fixture_shard(tmp_path)
    folder, manifest = fixture_shard(tmp_path, shard="shard-000-of-002")
    with pytest.raises(ValueError, match="Duplicate"):
        collect_results(tmp_path, "valid", allow_partial=True)
    manifest["weights_sha256"] = "changed-weights"
    atomic_json(folder / "manifest.json", manifest)
    with pytest.raises(ValueError, match="Different checkpoints"):
        collect_results(tmp_path, "valid", allow_partial=True)


def test_range_labels_respect_actual_configured_training_ranges():
    assert condition_range(0, None) == "clean"
    assert condition_range(-9, 10) == "within_training_range"
    assert condition_range(-18, 20) == "outside_training_range"
    assert condition_range(0, 0) == "outside_training_range"
    assert condition_range(-18, None, {"gain_min": -18, "gain_max": -3, "snr_min": 5, "snr_max": 20}) == "within_training_range"
