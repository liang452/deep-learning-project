from dataclasses import replace
import json
from pathlib import Path
import zipfile

import pandas as pd
import pytest

import notebook_setup as setup
import notebook_workflow as notebook
from final_config import TrainConfig, atomic_json


def test_detects_ice_and_uses_existing_scratch(tmp_path):
    scratch = tmp_path / "actual-scratch"
    scratch.mkdir()
    assert setup.on_pace({"SLURM_JOB_ID": "123"}, "compute-1", "Linux")
    assert not setup.on_pace({}, "macbook", "Darwin")
    assert setup.default_work_root(tmp_path / "project", {"SCRATCH": str(scratch)}, tmp_path, pace=True) == scratch / "dl_project"
    assert setup.default_work_root(tmp_path / "project", {}, tmp_path, pace=False) == tmp_path / "project/outputs/final"
    with pytest.raises(FileNotFoundError, match="WORK_ROOT"):
        setup.default_work_root(tmp_path, {}, tmp_path, pace=True)


def test_compatible_environment_is_reused_without_installing(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "compatible_current_kernel", lambda: [])
    monkeypatch.setattr(setup, "ensure_audio_tools", lambda *a, **k: {"ready": True})
    monkeypatch.setattr(setup.subprocess, "run", lambda *a, **k: pytest.fail("Unexpected installer"))
    report = setup.ensure_environment(tmp_path, tmp_path / "work")
    assert report["ready"] and not report["installed"]


def test_environment_installation_registers_a_kernel_instead_of_pip_into_current_kernel(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "compatible_current_kernel", lambda: ["missing packages"])
    monkeypatch.setattr(setup, "ensure_audio_tools", lambda *a, **k: {"ready": True})
    monkeypatch.setattr(setup, "find_conda", lambda _: "/existing/conda")
    monkeypatch.setattr(setup, "on_pace", lambda: True)
    commands = []
    monkeypatch.setattr(setup.subprocess, "run", lambda args, **kwargs: commands.append(args))
    report = setup.ensure_environment(tmp_path, tmp_path / "work")
    assert report["installed"] and not report["ready"]
    assert commands[0][:3] == ["/existing/conda", "env", "create"]
    assert "--prefix" in commands[0]
    assert commands[1][0].endswith("work/envs/dl_project/bin/python")
    assert commands[2][5:9] == ["--name", "dl_project", "--display-name", "Python (dl_project - ICE)"]
    kernel_environment = commands[2][9:]
    assert kernel_environment[:-3] == ["--env", "PYTHONNOUSERSITE", "1", "--env", "PYTHONPATH", "",
                                  "--env", "PYTHONHOME", "", "--env", "PYTHONUSERBASE", ""]
    assert kernel_environment[-3:] == ["--env", "PATH", setup.os.environ["PATH"]]


def test_installer_ignores_host_pip_configuration_and_python_paths(tmp_path, monkeypatch):
    inherited = {"PIP_EXTRA_INDEX_URL": "https://pypi.ngc.nvidia.com",
                 "PIP_CONFIG_FILE": "/host/pip.conf", "PIP_INDEX_URL": "https://host.invalid/simple",
                 "PIP_NO_BUILD_ISOLATION": "1", "PYTHONPATH": "/host/packages",
                 "PYTHONHOME": "/host/python", "PYTHONUSERBASE": "/host/user",
                 "VIRTUAL_ENV": "/host/env", "SLURM_JOB_ID": "1234", "CUDA_VISIBLE_DEVICES": "0"}
    for name, value in inherited.items():
        monkeypatch.setenv(name, value)
    environment = setup.installer_environment(tmp_path)
    for name in ("PIP_EXTRA_INDEX_URL", "PIP_NO_BUILD_ISOLATION", "PYTHONPATH", "PYTHONHOME",
                 "PYTHONUSERBASE", "VIRTUAL_ENV"):
        assert name not in environment
        assert setup.os.environ[name] == inherited[name]
    assert environment["PIP_CONFIG_FILE"] == setup.os.devnull
    assert environment["PIP_INDEX_URL"] == "https://pypi.org/simple"
    assert environment["PYTHONNOUSERSITE"] == "1"
    assert Path(environment["PIP_BUILD_CONSTRAINT"]).read_text() == setup.BUILD_CONSTRAINTS
    assert environment["SLURM_JOB_ID"] == "1234"
    assert environment["CUDA_VISIBLE_DEVICES"] == "0"


def test_partial_environment_is_repaired_with_clean_installer_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "compatible_current_kernel", lambda: ["missing dependencies"])
    monkeypatch.setattr(setup, "ensure_audio_tools", lambda *a, **k: {"ready": True})
    prefix_python = tmp_path / "work/envs/dl_project/bin/python"
    prefix_python.parent.mkdir(parents=True)
    prefix_python.touch()
    monkeypatch.setattr(setup, "_prefix_problems", lambda *args: ["incomplete pip install"])
    monkeypatch.setattr(setup, "find_conda", lambda _: "/existing/miniforge/bin/conda")
    monkeypatch.setattr(setup, "install_miniforge", lambda *_: pytest.fail("Miniforge was already installed"))
    monkeypatch.setenv("PIP_EXTRA_INDEX_URL", "https://pypi.ngc.nvidia.com")
    calls = []
    monkeypatch.setattr(setup.subprocess, "run", lambda args, **kwargs: calls.append((args, kwargs)))
    setup.ensure_environment(tmp_path, tmp_path / "work")
    assert calls[0][0][:3] == ["/existing/miniforge/bin/conda", "env", "update"]
    for args, kwargs in calls:
        assert "PIP_EXTRA_INDEX_URL" not in kwargs["env"]
        assert kwargs["env"]["PIP_CONFIG_FILE"] == setup.os.devnull
        assert kwargs["env"]["PIP_INDEX_URL"] == "https://pypi.org/simple"


def test_existing_scratch_environment_is_reused_without_conda_updates(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "compatible_current_kernel", lambda: ["current kernel needs switching"])
    monkeypatch.setattr(setup, "ensure_audio_tools", lambda *a, **k: {"ready": True})
    prefix_python = tmp_path / "work/envs/dl_project/bin/python"
    prefix_python.parent.mkdir(parents=True)
    prefix_python.touch()
    monkeypatch.setattr(setup, "_prefix_problems", lambda *args: [])
    monkeypatch.setattr(setup, "find_conda", lambda *_: pytest.fail("Conda should not be needed"))
    commands = []
    monkeypatch.setattr(setup.subprocess, "run", lambda args, **kwargs: commands.append(args))
    report = setup.ensure_environment(tmp_path, tmp_path / "work")
    assert not report["ready"]
    assert len(commands) == 2 and all(command[0] == str(prefix_python) for command in commands)


def test_audio_tools_in_conda_prefix_are_exposed_without_activation(tmp_path, monkeypatch):
    prefix = tmp_path / "env"
    (prefix / "bin").mkdir(parents=True)
    for name in ("ffmpeg", "ffprobe"):
        tool = prefix / "bin" / name
        tool.touch()
        tool.chmod(0o755)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(setup.subprocess, "run", lambda *a, **k: pytest.fail("Unexpected installer"))
    report = setup.ensure_audio_tools(tmp_path / "work", prefix)
    assert report["ready"] and not report["installed"]
    assert setup.shutil.which("ffmpeg") == str(prefix / "bin/ffmpeg")
    assert setup.shutil.which("ffprobe") == str(prefix / "bin/ffprobe")


def test_missing_audio_tools_are_installed_separately_from_trained_environment(tmp_path, monkeypatch):
    work, prefix = tmp_path / "work", tmp_path / "trained-env"
    prefix.mkdir()
    marker = prefix / "unchanged-model-environment"
    marker.write_text("preserve")
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(setup, "compatible_current_kernel", lambda: [])
    monkeypatch.setattr(setup.sys, "prefix", str(prefix))
    monkeypatch.setattr(setup, "find_conda", lambda _: "/existing/conda")
    calls = []
    def install(command, **kwargs):
        calls.append(command)
        binary_folder = work / "tools/ffmpeg/bin"
        binary_folder.mkdir(parents=True)
        for name in ("ffmpeg", "ffprobe"):
            tool = binary_folder / name
            tool.touch()
            tool.chmod(0o755)
    monkeypatch.setattr(setup.subprocess, "run", install)
    result = setup.ensure_environment(tmp_path, work)
    assert result["ready"]
    assert len(calls) == 1
    assert calls[0][:4] == ["/existing/conda", "create", "--prefix", str(work / "tools/ffmpeg")]
    assert list(prefix.iterdir()) == [marker] and marker.read_text() == "preserve"
    assert setup.shutil.which("ffprobe") == str(work / "tools/ffmpeg/bin/ffprobe")


def test_audio_tools_inspection_does_not_start_an_installer(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(setup.subprocess, "run", lambda *a, **k: pytest.fail("Unexpected installer"))
    report = setup.ensure_audio_tools(tmp_path / "work", tmp_path / "env", install=False)
    assert not report["ready"] and set(report["missing"]) == {"ffmpeg", "ffprobe"}


def test_miniforge_checksum_failure_prevents_execution(tmp_path, monkeypatch):
    monkeypatch.setattr(setup.platform, "system", lambda: "Linux")
    monkeypatch.setattr(setup.platform, "machine", lambda: "x86_64")
    def fetch(url, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("0" * 64 if url.endswith(".sha256") else "installer data")
        return path
    monkeypatch.setattr(setup, "_fetch", fetch)
    monkeypatch.setattr(setup.subprocess, "run", lambda *a, **k: pytest.fail("Unverified installer executed"))
    with pytest.raises(ValueError, match="checksum"):
        setup.install_miniforge(tmp_path)


@pytest.mark.parametrize("architecture", ["x86_64", "aarch64", "ppc64le"])
def test_miniforge_uses_matching_versioned_release_assets(tmp_path, monkeypatch, architecture):
    monkeypatch.setattr(setup.platform, "system", lambda: "Linux")
    monkeypatch.setattr(setup.platform, "machine", lambda: architecture)
    installer_data = b"verified installer"
    asset = f"Miniforge3-{setup.MINIFORGE_VERSION}-Linux-{architecture}.sh"
    base = f"https://github.com/conda-forge/miniforge/releases/download/{setup.MINIFORGE_VERSION}/"
    urls, commands = [], []

    def fetch(url, path):
        urls.append(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        if url.endswith(".sha256"):
            path.write_text(f"{setup.hashlib.sha256(installer_data).hexdigest()}  {asset}\n")
        else:
            path.write_bytes(installer_data)
        return path

    monkeypatch.setattr(setup, "_fetch", fetch)
    monkeypatch.setattr(setup.subprocess, "run", lambda args, **kwargs: commands.append(args))
    conda = setup.install_miniforge(tmp_path)
    assert urls == [base + asset, base + asset + ".sha256"]
    assert commands == [["bash", str(tmp_path / "cache/installers" / asset),
                         "-b", "-p", str(tmp_path / "tools/miniforge3")]]
    assert conda == str(tmp_path / "tools/miniforge3/bin/conda")
    assert not (tmp_path / "tools/miniforge3.installing").exists()


def test_source_bundle_is_complete_and_corruption_is_rejected_before_unpacking(tmp_path):
    root = Path(__file__).resolve().parents[1]
    archive = setup.build_source_bundle(root, tmp_path / "source.zip")
    destination = tmp_path / "extracted"
    setup.unpack_source_bundle(archive, destination)
    assert (destination / "final_training.py").exists()
    nb = json.loads((destination / "final_project.ipynb").read_text())
    assert all(not c.get("outputs") for c in nb["cells"])
    with zipfile.ZipFile(archive) as zipped:
        names = zipped.namelist()
        assert not any(name.startswith(("data/", "outputs/", ".git/")) for name in names)
        payloads = {name: zipped.read(name) for name in names}
    payloads["final_config.py"] += b"\n# corruption"
    corrupt = tmp_path / "corrupt.zip"
    with zipfile.ZipFile(corrupt, "w") as zipped:
        for name, content in payloads.items():
            zipped.writestr(name, content)
    with pytest.raises(ValueError, match="checksum"):
        setup.unpack_source_bundle(corrupt, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_recipe_cannot_change_after_training_starts(tmp_path):
    workflow = notebook.NotebookWorkflow(tmp_path, tmp_path / "work", TrainConfig())
    workflow._lock_recipe()
    workflow.config = replace(workflow.config, max_steps=5)
    with pytest.raises(ValueError, match="different recipe"):
        workflow._lock_recipe()


def test_training_all_is_sequential_resumes_and_stops_on_pause(tmp_path, monkeypatch):
    workflow = notebook.NotebookWorkflow(tmp_path, tmp_path / "work", TrainConfig())
    workflow.run_root.joinpath("control").mkdir(parents=True)
    workflow.run_root.joinpath("control/last.pt").touch()
    calls = []
    def fake_train(hq, noise, output, config, variant, device, **kwargs):
        calls.append((variant, kwargs["resume"]))
        return {"complete": variant == "control", "step": 4000 if variant == "control" else 100}
    monkeypatch.setattr(notebook, "train", fake_train)
    reports = workflow.train_all(device="cpu")
    assert calls == [("control", True), ("vocal", False)]
    assert len(reports) == 2


def test_benchmark_uses_a_separate_run_and_reports_serial_gpu_estimate(tmp_path, monkeypatch):
    workflow = notebook.NotebookWorkflow(tmp_path, tmp_path / "work", TrainConfig())
    def fake_train(hq, noise, output, config, *args, **kwargs):
        assert config.max_steps == 20
        output.mkdir(parents=True)
        pd.DataFrame({"training_seconds": [40.], "validation_seconds": [10.]}).to_csv(output / "history.csv", index=False)
        return {"complete": True, "step": 20}
    monkeypatch.setattr(notebook, "train", fake_train)
    report = workflow.benchmark(device="cpu")
    assert report["estimated_four_runs_hours_one_gpu"] == 4 * report["estimated_one_run_hours"]
    assert not workflow.run_root.exists()


def test_report_zip_omits_weights_and_import_is_idempotent(tmp_path):
    workflow = notebook.NotebookWorkflow(tmp_path, tmp_path / "remote", TrainConfig())
    workflow.report_root.mkdir(parents=True)
    (workflow.report_root / "example.csv").write_text("score\n1\n")
    folder = workflow.run_root / "control"
    folder.mkdir(parents=True)
    (folder / "history.csv").write_text("step\n4000\n")
    (folder / "last.pt").write_bytes(b"large checkpoint")
    workflow._lock_recipe()
    archive = workflow.package_report()
    with zipfile.ZipFile(archive) as zipped:
        assert not any(name.endswith(".pt") for name in zipped.namelist())
    local = notebook.NotebookWorkflow(tmp_path, tmp_path / "local", TrainConfig())
    local.import_report(archive)
    (local.report_root / "example.csv").write_text("locally regenerated\n")
    local.import_report(archive)
    assert (local.report_root / "example.csv").read_text() == "locally regenerated\n"


def test_report_archive_cannot_escape_experiment(tmp_path):
    workflow = notebook.NotebookWorkflow(tmp_path, tmp_path / "work", TrainConfig())
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("../outside.txt", "unexpected")
    with pytest.raises(ValueError, match="Unexpected"):
        workflow.import_report(archive)
    assert not (workflow.root.parent / "outside.txt").exists()
