"""Notebook-facing orchestration; all computation runs in the current kernel."""

from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import shutil
import time
import zipfile

import pandas as pd
import torch

from final_config import MODELS, VARIANTS, atomic_json, digest_json
from final_data import prepare_full_data
from final_training import code_fingerprints, load_train_model, runtime_details, train
from final_evaluation import evaluate, freeze_selection
from final_analysis import analyze, plot_training_curves
from final_qualitative import export_examples
from milestone_pipeline import _sha256_file


class NotebookWorkflow:
    def __init__(self, project_root, work_root, config, experiment="final_v1", data_root=None, notebook_dir=None):
        if not experiment or Path(experiment).name != experiment or experiment in (".", ".."):
            raise ValueError("EXPERIMENT must be a single directory name")
        self.project_root = Path(project_root).resolve()
        self.notebook_dir = Path(notebook_dir or project_root).resolve()
        self.work_root = Path(work_root).expanduser().resolve()
        self.config = config
        self.root = self.work_root / "experiments" / experiment
        self.data_root = Path(data_root).resolve() if data_root is not None else self.work_root / "data"
        self.hq_root, self.noise_root = self.data_root / "musdb18-hq", self.data_root / "musan/noise"
        self.run_root, self.result_root, self.report_root = self.root / "training", self.root / "evaluation", self.root / "report"
        self.root.mkdir(parents=True, exist_ok=True)
        torch.hub.set_dir(str(self.data_root / "torch-cache"))
        try:
            threads = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
        except ValueError:
            threads = 4
        torch.set_num_threads(threads)

    def require_gpu(self):
        if not torch.cuda.is_available():
            cuda_build = torch.version.cuda
            message = ("This kernel has a CPU-only PyTorch build." if cuda_build is None and os.name != "nt" else
                       "This kernel cannot see an allocated CUDA GPU.")
            raise RuntimeError(f"{message} Open this notebook in an ICE GPU Jupyter session and select "
                               "the dl_project kernel. Local analysis can run with RUN_EXPERIMENTS=False.")
        return runtime_details(torch.device("cuda"))

    def _lock_recipe(self):
        path = self.root / "config.json"
        values = asdict(self.config)
        if path.exists() and json.loads(path.read_text()) != values:
            raise ValueError("This experiment already has a different recipe. Restore its settings to resume, "
                             "or choose a new EXPERIMENT name before starting new runs.")
        atomic_json(path, values)

    def prepare_data(self, download=True):
        _, _, splits = prepare_full_data(self.data_root, allow_download=download)
        load_train_model(torch.device("cpu"))
        return pd.DataFrame([{"split": name, "songs": len(songs)} for name, songs in splits.items()])

    def benchmark(self, steps=20, device="cuda"):
        if device == "cuda":
            self.require_gpu()
        target = replace(self.config, max_steps=steps, validate_every=steps, checkpoint_every=steps)
        key = digest_json({"config": asdict(target), "code": code_fingerprints()})[:12]
        folder = self.root / "benchmark" / key
        started = time.perf_counter()
        report = train(self.hq_root, self.noise_root, folder, target, "control", device,
                       resume=(folder / "last.pt").exists(), progress=True)
        if not report["complete"]:
            return {**report, "message": "Benchmark paused. Rerun this cell to resume."}
        history = pd.read_csv(folder / "history.csv")
        seconds_per_step = history.training_seconds.sum() / steps
        per_validation = history.validation_seconds.mean()
        estimate = (seconds_per_step * self.config.max_steps + per_validation *
                    ((self.config.max_steps + self.config.validate_every - 1) // self.config.validate_every)) / 3600
        report.update({"seconds_per_training_step": seconds_per_step,
                       "estimated_one_run_hours": estimate, "estimated_four_runs_hours_one_gpu": estimate * 4,
                       "invocation_wall_seconds": time.perf_counter() - started,
                       "note": "Training/validation estimate; excludes downloads, setup, final grid, and allocation waits"})
        atomic_json(folder / "benchmark.json", report)
        return report

    def train_all(self, device="cuda"):
        if device == "cuda":
            self.require_gpu()
        self._lock_recipe()
        reports = []
        for variant in VARIANTS:
            folder = self.run_root / variant
            print(f"\n{variant}: training/resuming the matched run", flush=True)
            report = train(self.hq_root, self.noise_root, folder, self.config, variant, device,
                           resume=(folder / "last.pt").exists(), progress=True)
            reports.append({"model": variant, **report})
            if not report["complete"]:
                print("Training paused. Rerun this cell to continue; remaining variants have not started.", flush=True)
                break
        return pd.DataFrame(reports)

    def training_status(self):
        reports = []
        for variant in VARIANTS:
            folder = self.run_root / variant
            path = folder / "status.json"
            report = json.loads(path.read_text()) if path.exists() else {"complete": False, "step": 0}
            history = folder / "history.csv"
            if history.exists():
                report["last_logged_step"] = int(pd.read_csv(history).step.max())
            reports.append({"model": variant, **report})
        return pd.DataFrame(reports)

    def training_complete(self):
        status = self.training_status()
        return bool(status.complete.all() and (status.step == self.config.max_steps).all())

    def freeze(self):
        self._lock_recipe()
        return freeze_selection(self.run_root, self.config)

    def evaluate_all(self, split="test", device="cuda"):
        if device == "cuda":
            self.require_gpu()
        if split == "test":
            self.freeze()
        for model in MODELS:
            print(f"\n{split}: {model}", flush=True)
            evaluate(self.hq_root, self.noise_root, self.run_root, self.result_root,
                     self.config, model, split, device, num_shards=1)
        return self.evaluation_status(split)

    def evaluation_status(self, split="test"):
        expected = (50 if split == "test" else 14) * 36
        records = []
        for model in MODELS:
            paths = list((self.result_root / split / model).glob("shard-*/per_song.csv"))
            count = sum(len(pd.read_csv(path)) for path in paths)
            records.append({"model": model, "completed_rows": count, "expected_rows": expected,
                            "complete": count == expected})
        return pd.DataFrame(records)

    def analyze(self, split="test", allow_partial=False):
        return analyze(self.result_root, split, self.report_root / split, allow_partial)

    def training_curves(self):
        return plot_training_curves(self.run_root, self.report_root)

    def listening_examples(self, split="test", limit=2, device="cuda"):
        if device == "cuda":
            self.require_gpu()
        folder = self.report_root / split
        export_examples(self.hq_root, self.noise_root, self.run_root, folder / "listening_candidates.csv",
                        folder / "listening", self.config, split, device, limit)
        return sorted((folder / "listening").glob("example-*"))

    def package_report(self):
        """One download containing figures, CSVs, audio examples, and small run logs."""
        if not self.report_root.exists():
            raise FileNotFoundError("Generate report outputs before packaging them")
        destination = self.root / "final_report_artifacts.zip"
        temporary = destination.with_suffix(".zip.tmp")
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(self.report_root.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(self.root))
            for name in ("config.json", "training/selection.json"):
                path = self.root / name
                if path.exists():
                    archive.write(path, path.relative_to(self.root))
            for variant in VARIANTS:
                for filename in ("history.csv", "status.json", "manifest.json", "runtime.jsonl"):
                    path = self.run_root / variant / filename
                    if path.exists():
                        archive.write(path, path.relative_to(self.root))
        temporary.replace(destination)
        return destination

    def download_link(self, path):
        """Expose a scratch artifact through Jupyter's own file-serving root."""
        path = Path(path).resolve()
        folder = self.notebook_dir / "outputs/notebook_downloads"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / path.name
        if path != target.resolve():
            shutil.copy2(path, target)
        return target.relative_to(self.notebook_dir).as_posix()

    def import_report(self, archive_path):
        """Import a downloaded report ZIP for local notebook analysis, without overwriting work."""
        checksum = _sha256_file(archive_path)
        receipt = self.root / "imported_report.json"
        if receipt.exists() and json.loads(receipt.read_text())["archive_sha256"] == checksum:
            config_path = self.root / "config.json"
            if config_path.exists():
                from final_config import TrainConfig
                self.config = TrainConfig(**json.loads(config_path.read_text()))
            return self.root
        with zipfile.ZipFile(archive_path) as archive:
            payloads = {}
            for member in archive.infolist():
                path = Path(member.filename)
                if member.is_dir():
                    continue
                if (not path.parts or path.is_absolute() or ".." in path.parts or
                        path.parts[0] not in ("report", "training", "config.json") or path.suffix == ".pt"):
                    raise ValueError(f"Unexpected report archive entry: {member.filename}")
                content = archive.read(member)
                target = self.root / path
                if target.exists() and target.read_bytes() != content:
                    raise FileExistsError(f"Local report differs at {target}; choose a new EXPERIMENT to import it.")
                payloads[target] = content
        for path, content in payloads.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        config_path = self.root / "config.json"
        if config_path.exists():
            from final_config import TrainConfig
            self.config = TrainConfig(**json.loads(config_path.read_text()))
        atomic_json(receipt, {"archive_sha256": checksum})
        return self.root
