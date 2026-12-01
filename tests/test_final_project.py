from dataclasses import asdict, replace
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch

import final_data
import final_evaluation
from final_analysis import paired_comparison, hypothesis_evidence
from final_config import TrainConfig, digest_json
from final_data import TrainingClips, ValidationClips, extract_full_hq, split_songs
from final_training import train
from milestone_pipeline import Settings, condition_id, conditions


class TinyMask(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(.5))
        self.dropout = torch.nn.Dropout(.2)

    def forward(self, spectrum):
        return self.dropout(spectrum) * self.scale


@pytest.fixture
def clips(tmp_path, monkeypatch):
    hq, noise = tmp_path / "musdb18-hq", tmp_path / "noise"
    names = {"train": ["training-a", "training-b"], "valid": ["validation-a"], "test": ["testing-a"]}
    rng = np.random.default_rng(7)
    for split, songs in names.items():
        subset = "test" if split == "test" else "train"
        for name in songs:
            folder = hq / subset / name
            folder.mkdir(parents=True)
            for stem in final_data.STEMS:
                sf.write(folder / f"{stem}.wav", rng.normal(0, .03, (22050, 2)), 44100)
    noise.mkdir()
    for index in range(10):
        sf.write(noise / f"noise-{index}.wav", rng.normal(0, .02, 10000), 16000)
    monkeypatch.setattr(final_data, "split_songs", lambda root, split: names[split])
    monkeypatch.setattr(final_evaluation, "split_songs", lambda root, split: names[split])
    config = TrainConfig(clip_seconds=.25, batch_size=2, max_steps=4, validate_every=2,
                         checkpoint_every=1, validation_clips_per_song=1, num_workers=0)
    return hq, noise, config


def test_training_rejects_validation_only_data(tmp_path):
    (tmp_path / "train").mkdir()
    with pytest.raises(ValueError, match="Expected 86"):
        split_songs(tmp_path, "train")


def test_full_extraction_does_not_extract_archive_paths_outside_dataset(tmp_path):
    archive = tmp_path / "hq.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("wrapper/train/song/vocals.wav", b"train")
        zipped.writestr("wrapper/test/song/vocals.wav", b"test")
        zipped.writestr("../../train/escape/vocals.wav", b"escape")
        zipped.writestr("wrapper/train/song/unexpected.exe", b"unexpected")
    root = tmp_path / "extracted"
    extract_full_hq(archive, root)
    assert (root / "train/song/vocals.wav").read_bytes() == b"train"
    assert (root / "test/song/vocals.wav").read_bytes() == b"test"
    assert not (root / "train/escape").exists()
    assert not (root / "train/song/unexpected.exe").exists()


def test_sampling_is_paired_repeatable_and_noise_is_training_only(clips):
    hq, noise, config = clips
    config = replace(config, augmentation_probability=1.)
    datasets = {v: TrainingClips(hq, noise, config, v) for v in ("control", "vocal", "noise", "combined")}
    outputs = {v: ds.example(3) for v, ds in datasets.items()}
    assert outputs["control"][2]["gain_db"] == 0 and outputs["control"][2]["snr_db"] is None
    assert -12 <= outputs["vocal"][2]["gain_db"] <= -3
    assert 5 <= outputs["noise"][2]["snr_db"] <= 20
    assert outputs["combined"][2]["gain_db"] == outputs["vocal"][2]["gain_db"]
    assert outputs["combined"][2]["snr_db"] == outputs["noise"][2]["snr_db"]
    assert outputs["combined"][2]["noise_id"] == outputs["noise"][2]["noise_id"]
    heldout = {p.name for p in datasets["combined"].heldout_noise}
    assert outputs["combined"][2]["noise_id"] not in heldout
    for variant, ds in datasets.items():
        mixture, target, metadata = ds.example(3)
        np.testing.assert_array_equal(mixture, outputs[variant][0])
        np.testing.assert_array_equal(target, outputs[variant][1])
        assert np.max(np.abs(mixture)) <= .99001


def test_zero_probability_makes_all_variants_identical(clips):
    hq, noise, config = clips
    config = replace(config, augmentation_probability=0.)
    control = TrainingClips(hq, noise, config, "control")[0]
    for variant in ("vocal", "noise", "combined"):
        sample = TrainingClips(hq, noise, config, variant)[0]
        assert torch.equal(sample[0], control[0]) and torch.equal(sample[1], control[1])


def test_validation_is_fixed_and_uses_in_range_panel(clips):
    hq, noise, config = clips
    dataset = ValidationClips(hq, noise, config)
    assert len(dataset) == 4
    for index in range(4):
        a, b = dataset[index], dataset[index]
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_notebook_spawn_workers_preserve_stateless_samples(clips):
    from torch.utils.data import DataLoader
    hq, noise, config = clips
    dataset = TrainingClips(hq, noise, replace(config, max_steps=1), "combined")
    serial = next(iter(DataLoader(dataset, batch_size=2, num_workers=0)))
    spawned = next(iter(DataLoader(dataset, batch_size=2, num_workers=2, multiprocessing_context="spawn")))
    assert torch.equal(serial[0], spawned[0]) and torch.equal(serial[1], spawned[1])


def test_interrupt_saves_current_completed_update_and_can_resume(clips, tmp_path):
    import os
    import signal
    hq, noise, config = clips
    triggered = []
    class InterruptMask(TinyMask):
        def forward(self, spectrum):
            if not triggered:
                triggered.append(True)
                os.kill(os.getpid(), signal.SIGINT)
            return super().forward(spectrum)
    factory = lambda device: InterruptMask().to(device)
    previous = signal.getsignal(signal.SIGINT)
    folder = tmp_path / "interrupt"
    report = train(hq, noise, folder, config, "control", "cpu", model_factory=factory)
    assert not report["complete"] and report["step"] == 1
    assert torch.load(folder / "last.pt", weights_only=True)["step"] == 1
    assert signal.getsignal(signal.SIGINT) == previous
    report = train(hq, noise, folder, config, "control", "cpu", resume=True, model_factory=factory)
    assert report["complete"]


def test_training_resume_matches_uninterrupted_weights(clips, tmp_path):
    hq, noise, config = clips
    torch.set_num_threads(2)
    factory = lambda device: TinyMask().to(device)
    uninterrupted, resumed = tmp_path / "full", tmp_path / "resumed"
    full_report = train(hq, noise, uninterrupted, config, "combined", "cpu", model_factory=factory)
    partial = train(hq, noise, resumed, config, "combined", "cpu", stop_after_steps=2, model_factory=factory)
    assert partial["step"] == 2 and not partial["complete"]
    report = train(hq, noise, resumed, config, "combined", "cpu", resume=True, model_factory=factory)
    a = torch.load(uninterrupted / "last.pt", weights_only=True)
    b = torch.load(resumed / "last.pt", weights_only=True)
    assert report["complete"] and full_report["complete"]
    for name in a["state_dict"]:
        assert torch.equal(a["state_dict"][name], b["state_dict"][name])
    assert a["scheduler"] == b["scheduler"]
    # A final checkpoint can survive even if a kernel dies before writing status.
    (resumed / "status.json").unlink()
    restored = train(hq, noise, resumed, config, "combined", "cpu", resume=True, model_factory=factory)
    assert restored["complete"] and json.loads((resumed / "status.json").read_text())["complete"]
    with pytest.raises(FileExistsError):
        train(hq, noise, resumed, config, "combined", "cpu", model_factory=factory)
    with pytest.raises(ValueError, match="changed"):
        train(hq, noise, resumed, replace(config, learning_rate=.002), "combined", "cpu", resume=True, model_factory=factory)


def test_freezing_requires_completed_matched_runs(clips, tmp_path):
    from final_evaluation import freeze_selection
    _, _, config = clips
    tmp_path = tmp_path / "runs"
    tmp_path.mkdir()
    for variant in ("control", "vocal", "noise", "combined"):
        folder = tmp_path / variant
        folder.mkdir()
        manifest = {"config": asdict(config), "variant": variant, "initial_weights_sha256": "same"}
        (folder / "manifest.json").write_text(json.dumps(manifest))
        (folder / "status.json").write_text(json.dumps({"complete": True, "step": config.max_steps, "best_step": 2}))
        torch.save({"manifest_sha256": digest_json(manifest), "step": 2, "validation_mse": .2}, folder / "best.pt")
    selection = freeze_selection(tmp_path, config)
    assert len(selection["models"]) == 4
    (tmp_path / "combined/status.json").write_text(json.dumps({"complete": False, "step": 2, "best_step": 2}))
    with pytest.raises(ValueError, match="matched"):
        freeze_selection(tmp_path, config)


def test_evaluation_resumes_and_test_requires_frozen_selection(clips, tmp_path, monkeypatch):
    hq, noise, config = clips
    calls = []
    def estimate(audio, model, settings, diagnostics):
        diagnostics["float64_wiener_retry_starts_seconds"] = []
        calls.append(True)
        return audio
    monkeypatch.setattr(final_evaluation, "estimate_vocals", estimate)
    monkeypatch.setattr(final_evaluation, "score_vocals", lambda *_: {"sdr_db": 1., "si_sdr_db": 1., "status": "ok"})
    factory = lambda *args: TinyMask()
    out = tmp_path / "eval"
    frame = final_evaluation.evaluate(hq, noise, tmp_path, out, config, "pretrained", "valid", "cpu",
                                      max_conditions=2, separator_factory=factory)
    assert len(frame) == 2
    frame = final_evaluation.evaluate(hq, noise, tmp_path, out, config, "pretrained", "valid", "cpu",
                                      max_conditions=1, separator_factory=factory)
    assert len(frame) == 3 and len(calls) == 3
    with pytest.raises(ValueError, match="Freeze"):
        final_evaluation.evaluate(hq, noise, tmp_path, out, config, "pretrained", "test", "cpu", separator_factory=factory)


def test_hypothesis_aggregation_uses_songs_as_replicates():
    rows = []
    for model in ("control", "vocal", "noise", "combined"):
        for song in ("a", "b", "c"):
            for gain, snr in conditions(Settings()):
                value = {"control": 0., "vocal": 1., "noise": 1.5, "combined": 2.}[model]
                rows.append({"model": model, "song": song, "condition": condition_id(gain, snr),
                    "gain_db": gain, "snr_label": "none" if snr is None else str(snr), "sdr_db": value, "si_sdr_db": value})
    rows = pd.DataFrame(rows)
    comparisons = [("vocal", "control"), ("noise", "control"), ("combined", "vocal"), ("combined", "noise")]
    paired = pd.concat([paired_comparison(rows, a, b, Settings())[0] for a, b in comparisons])
    evidence = hypothesis_evidence(paired, Settings())
    assert len(evidence) == 24 and (evidence.n_songs == 3).all()
    assert (evidence.evidence == "positive").all()
    assert evidence[(evidence.hypothesis == "H1") & (evidence.metric == "si_sdr_db")].iloc[0].mean_delta_db == 1.
    singleton = hypothesis_evidence(paired[paired.song == "a"], Settings())
    assert (singleton.evidence == "insufficient_data").all()
    assert singleton.ci95_low.isna().all() and singleton.ci95_high.isna().all()
