import io
import json
import tarfile
import zipfile

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

import milestone_pipeline as pipeline
from data_setup import extract_hq, extract_noise, validation_names
from milestone_pipeline import Settings, conditions, make_mixture, score_vocals, split_noise, summarize


def test_full_grid_preserves_gain_snr_and_target():
    rng = np.random.default_rng(7)
    vocals, backing, noise = [rng.normal(size=(10000, 2)).astype(np.float32) for _ in range(3)]
    assert len(conditions(Settings())) == 36
    for gain, snr in conditions(Settings()):
        mixture, target, levels = make_mixture(vocals, backing, noise, gain, snr)
        assert levels["achieved_gain_db_before_peak_scale"] == pytest.approx(gain, abs=1e-5)
        if snr is not None:
            assert levels["achieved_snr_db"] == pytest.approx(snr, abs=1e-5)
        np.testing.assert_allclose(target, vocals * 10 ** (gain / 20) * levels["shared_peak_scale"], atol=1e-7)
        reconstructed = (backing + vocals * 10 ** (gain / 20) +
                         noise * levels["noise_scale_before_peak_scale"]) * levels["shared_peak_scale"]
        np.testing.assert_allclose(mixture, reconstructed, atol=1e-7)
        assert np.max(np.abs(mixture)) <= 0.99001


def test_noise_split_and_excerpt_are_stable(tmp_path):
    for index in range(10):
        sf.write(tmp_path / f"noise{index}.wav", np.arange(1000, dtype=float) / 10000, 16000)
    settings = Settings()
    validation, training = split_noise(tmp_path, settings)
    assert len(validation) == 2
    assert not set(validation) & set(training)
    assert (validation, training) == split_noise(tmp_path, settings)
    a, metadata = pipeline.noise_for_song(tmp_path, validation, "song", 5000, settings)
    b, other = pipeline.noise_for_song(tmp_path, validation, "song", 5000, settings)
    assert metadata == other and metadata["noise_repeated"]
    np.testing.assert_array_equal(a, b)
    assert a.shape == (5000, 2)


def test_metric_values_and_silence_policy():
    rng = np.random.default_rng(9)
    reference = rng.normal(size=(8000, 2))
    estimate = reference + rng.normal(size=reference.shape) * 0.1
    scores = score_vocals(reference, estimate, sample_rate=8000)
    assert scores["status"] == "ok"
    assert 18 < scores["sdr_db"] < 22
    assert 18 < scores["si_sdr_db"] < 22
    scaled = score_vocals(reference * 0.5, estimate * 0.5, sample_rate=8000)
    assert scaled["si_sdr_db"] == pytest.approx(scores["si_sdr_db"], abs=1e-6)
    assert score_vocals(reference * 0, estimate)["status"] == "silent_reference"
    assert score_vocals(reference, estimate * 0)["status"] == "silent_estimate"


def test_paired_results_align_songs_and_show_missing_counts(tmp_path):
    results = pd.DataFrame([
        {"song": "b", "condition": "gain-9_snr10", "gain_db": -9, "snr_label": "10", "sdr_db": 1., "si_sdr_db": 0., "status": "ok"},
        {"song": "a", "condition": "gain0_snrnone", "gain_db": 0, "snr_label": "none", "sdr_db": 7., "si_sdr_db": 6., "status": "ok"},
        {"song": "b", "condition": "gain0_snrnone", "gain_db": 0, "snr_label": "none", "sdr_db": 3., "si_sdr_db": 2., "status": "ok"},
        {"song": "a", "condition": "gain-9_snr10", "gain_db": -9, "snr_label": "10", "sdr_db": np.nan, "si_sdr_db": np.nan, "status": "silent_estimate"},
    ])
    summary, paired = summarize(results, tmp_path)
    row = summary[summary.condition == "gain-9_snr10"].iloc[0]
    assert row.sdr_db_n == 1 and row.n_rows == 2
    assert row.delta_sdr_db_mean == -2
    assert paired[paired.song == "b"].delta_si_sdr_db.min() == -2


def test_extraction_uses_only_requested_regular_files(tmp_path):
    archive = tmp_path / "hq.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for stem in ("vocals", "bass", "drums", "other", "mixture"):
            zipped.writestr(f"musdb18hq/train/song/{stem}.wav", b"audio")
        zipped.writestr("test/song/vocals.wav", b"test data")
        zipped.writestr("../../escape", b"unsafe")
    extract_hq(archive, tmp_path / "hq", ["song"])
    assert len(list((tmp_path / "hq").rglob("*.wav"))) == 5
    assert not (tmp_path / "hq/test").exists()
    noise_archive = tmp_path / "noise.tar.gz"
    with tarfile.open(noise_archive, "w:gz") as tar:
        for name in ("musan/noise/a.wav", "musan/music/b.wav", "musan/noise/../../escape"):
            info = tarfile.TarInfo(name)
            info.size = 5
            tar.addfile(info, io.BytesIO(b"audio"))
    extract_noise(noise_archive, tmp_path / "noise")
    assert [p.name for p in (tmp_path / "noise").rglob("*.wav")] == ["a.wav"]
    assert not (tmp_path / "escape").exists()


def test_checkpoint_resume_and_incompatible_settings(tmp_path, monkeypatch):
    import torch

    name = validation_names()[0]
    hq, noise = tmp_path / "hq", tmp_path / "noise"
    song_dir = hq / "train" / name
    song_dir.mkdir(parents=True)
    noise.mkdir()
    rng = np.random.default_rng(3)
    for stem in ("vocals", "bass", "drums", "other"):
        sf.write(song_dir / f"{stem}.wav", rng.normal(0, .01, (5000, 2)), 44100)
    for index in range(2):
        sf.write(noise / f"noise{index}.wav", rng.normal(0, .01, 5000), 44100)
    calls = []
    monkeypatch.setattr(pipeline, "estimate_vocals", lambda audio, *_, **kwargs: calls.append(True) or audio)
    monkeypatch.setattr(pipeline, "score_vocals", lambda *_: {"sdr_db": 1., "si_sdr_db": 2., "status": "ok"})
    separator = torch.nn.Linear(1, 1)
    settings = Settings(gains_db=(0,), snrs_db=(None, 10))
    out = tmp_path / "results"
    result = pipeline.run_evaluation(hq, noise, out, settings, separator, names=[name])
    assert len(result) == 2 and len(calls) == 2
    pipeline.run_evaluation(hq, noise, out, settings, separator, names=[name])
    assert len(calls) == 2
    assert json.loads((out / "manifest.json").read_text())["songs"] == [name]
    with pytest.raises(ValueError, match="changed"):
        pipeline.run_evaluation(hq, noise, out, Settings(gains_db=(0,), snrs_db=(None,)), separator, names=[name])


def test_nonfinite_chunk_retries_without_changing_other_chunks(monkeypatch):
    import torch
    import openunmix.predict

    settings = Settings(sample_rate=8000, chunk_seconds=1., context_seconds=.1)
    audio = np.random.default_rng(10).normal(size=(17000, 2)).astype(np.float32)
    calls = []

    def separate(chunk, **kwargs):
        calls.append(len(chunk[0]))
        estimate = chunk * 2
        if len(calls) == 1:
            estimate = torch.full_like(chunk, float("nan"))
        return {"vocals": estimate[None]}

    monkeypatch.setattr(openunmix.predict, "separate", separate)
    monkeypatch.setattr(pipeline, "_retry_float64_wiener", lambda chunk, *_: chunk.numpy().T * 2)
    diagnostics = {}
    with pytest.warns(RuntimeWarning, match="float64 Wiener"):
        estimate = pipeline.estimate_vocals(audio, object(), settings, diagnostics=diagnostics)
    np.testing.assert_array_equal(estimate, audio * 2)
    assert diagnostics["float64_wiener_retry_starts_seconds"] == [0.]
    assert len(calls) == 3


def test_retry_does_not_hide_persistent_invalid_audio(monkeypatch):
    import torch
    import openunmix.predict

    audio = np.ones((5000, 2), dtype=np.float32)
    monkeypatch.setattr(openunmix.predict, "separate", lambda chunk, **kwargs: {
        "vocals": torch.full_like(chunk[None], float("nan"))})
    monkeypatch.setattr(pipeline, "_retry_float64_wiener", lambda chunk, *_: chunk.numpy().T * np.nan)
    with pytest.warns(RuntimeWarning), pytest.raises(ValueError, match="even after"):
        pipeline.estimate_vocals(audio, object(), Settings())
    with pytest.raises(ValueError, match="input contains nonfinite"):
        pipeline.estimate_vocals(audio * np.nan, object(), Settings())


def test_discarded_context_does_not_change_legacy_finite_outputs(monkeypatch):
    import openunmix.predict

    settings = Settings(sample_rate=8000, chunk_seconds=1., context_seconds=.1)
    audio = np.ones((16000, 2), dtype=np.float32)
    calls = []

    def separate(chunk, **kwargs):
        estimate = chunk.clone()
        # Only corrupt context that is trimmed away, matching the old finite path.
        if not calls:
            estimate[:, -1] = float("nan")
        else:
            estimate[:, 0] = float("nan")
        calls.append(True)
        return {"vocals": estimate[None]}

    monkeypatch.setattr(openunmix.predict, "separate", separate)
    monkeypatch.setattr(pipeline, "_retry_float64_wiener", lambda *_: pytest.fail("Unnecessary retry"))
    diagnostics = {}
    np.testing.assert_array_equal(pipeline.estimate_vocals(audio, object(), settings, diagnostics), audio)
    assert diagnostics["float64_wiener_retry_starts_seconds"] == []


def test_manifest_migration_only_accepts_exact_known_compatible_fix():
    legacy = {"pipeline_sha256": pipeline._LEGACY_FINITE_PIPELINE_SHA256,
              "settings": {"seed": 4644}, "source_sha256": {"song": "unchanged"}}
    current = {**legacy, "pipeline_sha256": "new-code", "inference_numerics": pipeline._INFERENCE_NUMERICS}
    migrated = pipeline._validate_resume_manifest(legacy, current)
    assert migrated["pipeline_sha256"] == "new-code"
    assert migrated["pipeline_history"][0]["pipeline_sha256"] == legacy["pipeline_sha256"]
    assert pipeline._validate_resume_manifest(migrated, current) == migrated
    for incompatible in [
        {**legacy, "settings": {"seed": 123}},
        {**legacy, "source_sha256": {"song": "changed"}},
        {**legacy, "pipeline_sha256": "unrecognized-code"},
        {**legacy, "inference_numerics": "different-protocol"},
    ]:
        with pytest.raises(ValueError, match="changed"):
            pipeline._validate_resume_manifest(incompatible, current)
