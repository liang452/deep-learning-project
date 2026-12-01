"""Matched UMXHQ fine-tuning with deterministic clips and resumable state."""

from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import platform
import signal
import socket
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from final_config import VARIANTS, atomic_json, digest_json
from final_data import TrainingClips, ValidationClips, dataset_fingerprint
from milestone_pipeline import _atomic_csv, _sha256_file


def resolve_device(request):
    if request == "auto":
        request = "cuda" if torch.cuda.is_available() else "cpu"
    if request not in ("cuda", "cpu"):
        raise ValueError("Use cpu, cuda, or auto; MPS is not assumed supported")
    if request == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no GPU is visible. Run inside an ICE GPU allocation.")
    return torch.device(request)


def runtime_details(device):
    import importlib.metadata
    return {"host": socket.gethostname(), "python": platform.python_version(),
            "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "cpu_threads": torch.get_num_threads(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "versions": {"python": platform.python_version(), **{p: importlib.metadata.version(p) for p in
                         ("torch", "openunmix", "torchaudio", "numpy", "scipy", "soundfile", "museval", "fast-bss-eval", "pandas")}}}


def code_fingerprints():
    root = Path(__file__).parent
    return {name: _sha256_file(root / name) for name in
            ("final_config.py", "final_data.py", "final_training.py", "milestone_pipeline.py")}


def load_train_model(device):
    from openunmix import umxhq_spec
    model = umxhq_spec(targets=["vocals"], pretrained=True, device=str(device))["vocals"]
    # Train the complete vocal network, including input/output affine parameters
    # and BatchNorm affine parameters/statistics. Retain pretrained normalization.
    model.requires_grad_(True)
    return model.to(device)


def make_encoder(device):
    from openunmix.transforms import make_filterbanks, ComplexNorm
    stft, _ = make_filterbanks(n_fft=4096, n_hop=1024, center=False, sample_rate=44100)
    return torch.nn.Sequential(stft, ComplexNorm(mono=False)).to(device)


def magnitude_loss(model, encoder, mixture, target):
    with torch.no_grad():
        magnitude, reference = encoder(mixture), encoder(target)
    return torch.nn.functional.mse_loss(model(magnitude), reference)


def validation_loss(model, encoder, loader, device):
    model.eval()
    total, count = 0.0, 0
    with torch.inference_mode():
        for mixture, target in loader:
            mixture, target = mixture.to(device), target.to(device)
            loss = magnitude_loss(model, encoder, mixture, target)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite validation loss")
            total += float(loss) * len(mixture)
            count += len(mixture)
    if not count:
        raise ValueError("Empty validation panel")
    return total / count


def _atomic_checkpoint(path, state):
    temporary = Path(path).with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train(hq_root, noise_root, output_dir, config, variant, device="auto", resume=False,
          stop_after_steps=None, model_factory=None, progress=False):
    """One fixed-budget run. No variant-dependent early stopping or LR adaptation.

    Select the lowest MSE checkpoint on an identical four-condition, in-range
    validation panel. Test songs and outside-range stress levels never select
    checkpoints. Seed/clip sampling and optimizer budget match across variants.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    if stop_after_steps is not None and stop_after_steps < 1:
        raise ValueError("stop_after_steps must be positive")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = resolve_device(device)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    last_path = output_dir / "last.pt"
    if last_path.exists() and not resume:
        raise FileExistsError(f"{last_path} exists. Use --resume or a new run directory.")
    if resume and not last_path.exists():
        raise FileNotFoundError(f"No resumable checkpoint: {last_path}")
    training = TrainingClips(hq_root, noise_root, config, variant)
    validation = ValidationClips(hq_root, noise_root, config)
    model = (model_factory or load_train_model)(device)
    model.requires_grad_(True)
    encoder = make_encoder(device)
    state_hash = digest_json({name: _tensor_digest(tensor) for name, tensor in model.state_dict().items()})
    manifest = {"config": asdict(config), "variant": variant,
                "initial_weights_sha256": state_hash, "source_code": code_fingerprints(),
                "runtime_versions": runtime_details(device)["versions"],
                "source_sha256": dataset_fingerprint(hq_root, noise_root,
                    {"train": training.names, "valid": validation.names},
                    training.training_noise + training.heldout_noise),
                "train_songs": training.names, "validation_songs": validation.names,
                "noise_split": {
                    "training": [p.relative_to(noise_root).as_posix() for p in training.training_noise],
                    "validation": [p.relative_to(noise_root).as_posix() for p in training.heldout_noise]},
                "trainable_parameters": [name for name, p in model.named_parameters() if p.requires_grad],
                "selection": "minimum magnitude MSE on fixed in-range validation panel; no early stopping",
                "architecture": str(model)}
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Training data, code, model, dependencies, or configuration changed; choose a new run directory")
    atomic_json(manifest_path, manifest)
    manifest_hash = digest_json(manifest)
    with (output_dir / "runtime.jsonl").open("a") as stream:
        stream.write(json.dumps(runtime_details(device)) + "\n")
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: config.final_lr_fraction +
                (1 - config.final_lr_fraction) * (1 + math.cos(math.pi * min(step, config.max_steps) / config.max_steps)) / 2)
    step, best_loss, best_step = 0, math.inf, None
    history, loss_sum, examples, train_seconds = [], 0.0, 0, 0.0
    if resume:
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        if state["manifest_sha256"] != manifest_hash:
            raise ValueError("Checkpoint does not match this run's manifest")
        model.load_state_dict(state["state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step, best_loss, best_step = state["step"], state["best_loss"], state["best_step"]
        history = state["history"]
        loss_sum, examples, train_seconds = state["loss_sum"], state["examples"], state["train_seconds"]
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state["cuda_rng"]:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    if step >= config.max_steps:
        report = {"step": step, "best_step": best_step, "best_validation_mse": best_loss,
                  "complete": True, "manifest_sha256": manifest_hash}
        atomic_json(output_dir / "status.json", report)
        return report
    # Sequential sample indices already encode random song selection/crops.
    # A private loader generator avoids perturbing the network dropout RNG.
    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(training, batch_size=config.batch_size,
                        sampler=range(step * config.batch_size, len(training)),
                        num_workers=config.num_workers, generator=generator,
                        pin_memory=device.type == "cuda",
                        **({"multiprocessing_context": "spawn"} if config.num_workers else {}))
    valid_loader = DataLoader(validation, batch_size=config.batch_size, num_workers=0,
                              generator=torch.Generator().manual_seed(config.seed))
    stop_requested = [False]
    previous_handlers = {}

    def request_stop(signum, frame):
        stop_requested[0] = True

    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        previous_handlers[signum] = signal.signal(signum, request_stop)

    def save_state():
        _atomic_checkpoint(last_path, {"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "step": step, "best_step": best_step,
            "best_loss": best_loss, "history": history, "loss_sum": loss_sum,
            "examples": examples, "train_seconds": train_seconds,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            "manifest_sha256": manifest_hash, "config": asdict(config), "variant": variant})

    invocation_start = step
    bar = tqdm(total=config.max_steps, initial=step, desc=f"Train {variant}", disable=not progress)
    try:
        started = time.perf_counter()
        for mixture, target in loader:
            model.train()
            optimizer.zero_grad(set_to_none=True)
            mixture, target = mixture.to(device, non_blocking=True), target.to(device, non_blocking=True)
            loss = magnitude_loss(model, encoder, mixture, target)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite training loss at step {step + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            step += 1
            bar.update(1)
            if step % 10 == 0:
                bar.set_postfix(mse=f"{float(loss.detach()):.4f}")
            loss_sum += float(loss.detach()) * len(mixture)
            examples += len(mixture)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_seconds += time.perf_counter() - started
            stopping = stop_requested[0] or (stop_after_steps is not None and step - invocation_start >= stop_after_steps)
            should_validate = step % config.validate_every == 0 or step == config.max_steps
            if should_validate:
                started = time.perf_counter()
                valid_mse = validation_loss(model, encoder, valid_loader, device)
                if valid_mse < best_loss:
                    best_loss, best_step = valid_mse, step
                    _atomic_checkpoint(output_dir / "best.pt", {"state_dict": model.state_dict(),
                        "step": step, "validation_mse": valid_mse, "manifest_sha256": manifest_hash,
                        "config": asdict(config), "variant": variant})
                history.append({"step": step, "training_mse": loss_sum / examples,
                                "validation_mse": valid_mse, "learning_rate": optimizer.param_groups[0]["lr"],
                                "training_seconds": train_seconds, "validation_seconds": time.perf_counter() - started,
                                "examples": examples, "best_step": best_step})
                _atomic_csv(pd.DataFrame(history), output_dir / "history.csv")
                print(json.dumps(history[-1]), flush=True)
                loss_sum, examples, train_seconds = 0.0, 0, 0.0
            if step % config.checkpoint_every == 0 or should_validate or stopping:
                save_state()
            if stopping:
                break
            started = time.perf_counter()
    finally:
        bar.close()
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
    report = {"step": step, "best_step": best_step,
              "best_validation_mse": best_loss if math.isfinite(best_loss) else None,
              "complete": step == config.max_steps, "manifest_sha256": manifest_hash}
    atomic_json(output_dir / "status.json", report)
    return report


def _tensor_digest(tensor):
    import hashlib
    return hashlib.sha256(tensor.detach().cpu().numpy().tobytes()).hexdigest()
