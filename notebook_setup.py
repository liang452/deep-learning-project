"""Standard-library-only setup for an ICE-hosted Jupyter kernel.

This module can run before the project dependencies are installed. It does not
modify the Jupyter server's Python environment or the user's shell startup files.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess
import sys
import urllib.request
import zipfile


# Unversioned installer aliases have no matching .sha256 release asset.
# Pin both downloads to the same release and use its versioned asset names.
MINIFORGE_VERSION = "26.9.4-2"
BUILD_CONSTRAINTS = "setuptools==80.9.0\nwheel==0.45.1\n"


SOURCE_FILES = (
    "notebook_setup.py", "notebook_workflow.py", "final_project.ipynb", "final_project.py",
    "final_config.py", "final_data.py", "final_training.py", "final_evaluation.py", "final_analysis.py",
    "final_qualitative.py", "data_setup.py", "milestone_pipeline.py", "configs/final.json",
    "environment.yml", "requirements.txt", "README.md", "pace/README.md",
)


def build_source_bundle(project_root, destination):
    """Small source-only upload; omit data, credentials, outputs, and notebook media."""
    project_root, destination = Path(project_root), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payloads = {}
    for name in SOURCE_FILES:
        content = (project_root / name).read_bytes()
        if name.endswith(".ipynb"):
            notebook = json.loads(content)
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    cell["outputs"], cell["execution_count"] = [], None
            notebook.get("metadata", {}).pop("widgets", None)
            content = (json.dumps(notebook, indent=1, ensure_ascii=False) + "\n").encode()
        payloads[name] = content
    manifest = {"format": 1, "files": {name: hashlib.sha256(content).hexdigest()
                                       for name, content in payloads.items()}}
    temporary = destination.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in payloads.items():
            archive.writestr(name, content)
        archive.writestr("source_bundle.json", json.dumps(manifest, indent=2))
    temporary.replace(destination)
    return destination


def unpack_source_bundle(archive_path, destination):
    """Verify the complete bundle before updating any source files."""
    destination = Path(destination)
    with zipfile.ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("source_bundle.json"))
        if manifest.get("format") != 1 or set(manifest.get("files", {})) != set(SOURCE_FILES):
            raise ValueError("Unexpected source bundle contents. Upload the project's final_project_source.zip.")
        if sum(archive.getinfo(name).file_size for name in SOURCE_FILES) > 20 * 1024 * 1024:
            raise ValueError("Source bundle is unexpectedly large")
        payloads = {name: archive.read(name) for name in SOURCE_FILES}
        for name, content in payloads.items():
            if hashlib.sha256(content).hexdigest() != manifest["files"][name]:
                raise ValueError(f"Source bundle checksum mismatch: {name}")
    for name, content in payloads.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.read_bytes() != content:
            target.write_bytes(content)
    return destination


def on_pace(environ=None, hostname=None, system=None):
    environ = os.environ if environ is None else environ
    hostname = socket.gethostname() if hostname is None else hostname
    system = platform.system() if system is None else system
    return system == "Linux" and (bool(environ.get("SLURM_JOB_ID")) or
                                  any(token in hostname.lower() for token in ("pace", "ice-", "ice.")))


def default_work_root(project_root, environ=None, home=None, pace=None):
    environ = os.environ if environ is None else environ
    home = Path.home() if home is None else Path(home)
    pace = on_pace(environ=environ) if pace is None else pace
    if environ.get("DL_PROJECT_WORK_ROOT"):
        return Path(environ["DL_PROJECT_WORK_ROOT"]).expanduser().resolve()
    if not pace:
        return Path(project_root).resolve() / "outputs/final"
    candidates = [Path(environ["SCRATCH"]).expanduser()] if environ.get("SCRATCH") else []
    candidates.append(home / "scratch")
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve() / "dl_project"
    raise FileNotFoundError("ICE scratch storage was not detected. Set WORK_ROOT in the notebook "
                            "to your scratch directory; no terminal configuration is needed.")


def configure_caches(work_root, data_root=None):
    work_root = Path(work_root).expanduser().resolve()
    data_root = Path(data_root) if data_root is not None else work_root / "data"
    paths = {"MPLCONFIGDIR": work_root / "cache/matplotlib",
             "XDG_CACHE_HOME": work_root / "cache",
             "CONDA_PKGS_DIRS": work_root / "cache/conda-packages",
             "PIP_CACHE_DIR": work_root / "cache/pip",
             "TORCH_HOME": data_root / "torch-cache"}
    for name, path in paths.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    threads = os.environ.get("SLURM_CPUS_PER_TASK", "4")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = threads
    return work_root


def compatible_current_kernel():
    problems = []
    if sys.version_info[:2] != (3, 12):
        problems.append("Python 3.12 is required for the shared project environment")
    pinned = {"torch": "2.8.0", "torchaudio": "2.8.0", "openunmix": "1.3.0",
              "musdb": "0.4.3", "museval": "0.4.1", "fast-bss-eval": "0.1.4"}
    for name, expected in pinned.items():
        try:
            actual = importlib.metadata.version(name).split("+")[0]
        except importlib.metadata.PackageNotFoundError:
            actual = "not installed"
        if actual != expected:
            problems.append(f"{name}: {actual}; expected {expected}")
    for name in ("numpy", "scipy", "pandas", "soundfile", "matplotlib", "ipykernel", "ipython", "tqdm"):
        try:
            importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            problems.append(f"{name} is not installed")
    if not problems and on_pace():
        import torch
        if torch.version.cuda is None:
            problems.append("ICE requires a CUDA-enabled PyTorch build")
    return problems


def find_conda(work_root):
    candidates = [os.environ.get("CONDA_EXE"), shutil.which("conda"),
                  str(Path(work_root) / "tools/miniforge3/bin/conda")]
    for prefix in (Path(sys.prefix), Path(sys.base_prefix), Path(sys.prefix).parent.parent):
        candidates.extend(str(prefix / location) for location in ("bin/conda", "condabin/conda"))
    for name in ("miniforge3", "miniconda3", "anaconda3"):
        candidates.append(str(Path.home() / name / "bin/conda"))
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return str(Path(candidate).resolve())
    return None


def installer_environment(work_root):
    """Keep the host Jupyter container's Python and pip settings out of setup."""
    work_root = Path(work_root).resolve()
    environment = {name: value for name, value in os.environ.items()
                   if not name.startswith("PIP_") and name not in
                   ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE", "VIRTUAL_ENV")}
    constraints = work_root / "cache/installers/build-constraints.txt"
    constraints.parent.mkdir(parents=True, exist_ok=True)
    constraints.write_text(BUILD_CONSTRAINTS)
    environment.update({"CONDA_ALWAYS_YES": "true", "PYTHONNOUSERSITE": "1",
                        "PIP_CONFIG_FILE": os.devnull, "PIP_INDEX_URL": "https://pypi.org/simple",
                        "PIP_CACHE_DIR": str(work_root / "cache/pip"),
                        "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_BUILD_CONSTRAINT": str(constraints)})
    return environment


def _fetch(url, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "dl-project-notebook/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as out:
        shutil.copyfileobj(response, out, length=1024 * 1024)
    temporary.replace(path)
    return path


def install_miniforge(work_root):
    system = platform.system()
    architecture = {"AMD64": "x86_64", "arm64": "aarch64"}.get(platform.machine(), platform.machine())
    if system != "Linux" or architecture not in ("x86_64", "aarch64", "ppc64le"):
        raise RuntimeError("Automatic Miniforge installation is supported on ICE Linux nodes. "
                           "Use the existing local dl_project kernel on your Mac.")
    name = f"Miniforge3-{MINIFORGE_VERSION}-Linux-{architecture}.sh"
    base = f"https://github.com/conda-forge/miniforge/releases/download/{MINIFORGE_VERSION}/"
    cache = Path(work_root) / "cache/installers"
    installer = _fetch(base + name, cache / name)
    checksum_file = _fetch(base + name + ".sha256", cache / (name + ".sha256"))
    expected = re.search(r"\b[0-9a-fA-F]{64}\b", checksum_file.read_text())
    actual = hashlib.sha256(installer.read_bytes()).hexdigest()
    if expected is None or actual != expected.group(0).lower():
        raise ValueError("Miniforge installer checksum verification failed; rerun setup to download it again")
    prefix = Path(work_root) / "tools/miniforge3"
    marker = prefix.with_name("miniforge3.installing")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    if prefix.exists():
        if marker.exists() and not (prefix / "bin/conda").exists():
            shutil.rmtree(prefix)
        else:
            raise FileExistsError(f"Incomplete or unexpected Conda installation at {prefix}; inspect it before retrying")
    marker.write_text("Notebook-managed Miniforge installation\n")
    subprocess.run(["bash", str(installer), "-b", "-p", str(prefix)],
                   env=installer_environment(work_root), check=True)
    marker.unlink(missing_ok=True)
    return str(prefix / "bin/conda")


def ensure_audio_tools(work_root, python_prefix=None, install=True):
    """Expose FFmpeg to kernels that have not run `conda activate`.

    Repair existing installations in a separate tools prefix, preserving every
    Python package version recorded by completed training runs.
    """
    work_root = Path(work_root).resolve()
    python_prefix = Path(python_prefix or sys.prefix).resolve()
    tools_prefix = work_root / "tools/ffmpeg"
    entries = [str(python_prefix / "bin"), str(tools_prefix / "bin"),
               *os.environ.get("PATH", "").split(os.pathsep)]
    search_path = os.pathsep.join(dict.fromkeys(entry for entry in entries if entry))
    tools = {name: shutil.which(name, path=search_path) for name in ("ffmpeg", "ffprobe")}
    missing = [name for name, path in tools.items() if path is None]
    if missing and not install:
        return {"ready": False, "missing": missing, "installed": False}
    if missing:
        conda = find_conda(work_root) or install_miniforge(work_root)
        command = [conda, "install" if (tools_prefix / "conda-meta").is_dir() else "create",
                   "--prefix", str(tools_prefix), "--override-channels", "--channel", "conda-forge",
                   "--yes", "ffmpeg"]
        print("Installing FFmpeg/ffprobe on scratch in a separate tools environment. "
              "Existing project package versions are preserved.", flush=True)
        subprocess.run(command, env=installer_environment(work_root), check=True)
        tools = {name: shutil.which(name, path=search_path) for name in tools}
        if not all(tools.values()):
            raise RuntimeError(f"FFmpeg installation did not provide both executables: {tools}")
    os.environ["PATH"] = search_path
    return {"ready": True, "tools": tools, "installed": bool(missing)}


def ensure_environment(project_root, work_root, install=True):
    """Reuse a compatible kernel or create an isolated Conda env and user kernel.

    A kernel switch is a Jupyter UI action; installing packages cannot change
    the executable of the already running kernel.
    """
    project_root, work_root = Path(project_root).resolve(), Path(work_root).resolve()
    configure_caches(work_root)
    problems = compatible_current_kernel()
    if not problems:
        audio_tools = ensure_audio_tools(work_root, install=install)
        if not audio_tools["ready"]:
            return {"ready": False, "installed": False, "problems": audio_tools["missing"],
                    "message": "Run the setup cell with installation enabled to prepare FFmpeg/ffprobe."}
        return {"ready": True, "python": sys.executable, "installed": False,
                "message": "Current kernel already has the project dependencies."}
    if not install:
        return {"ready": False, "installed": False, "problems": problems,
                "message": "Run the environment setup cell with installation enabled."}
    prefix = work_root / "envs/dl_project"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    python = prefix / "bin/python"
    environment = installer_environment(work_root)
    ready_prefix = python.exists() and not _prefix_problems(python, project_root, environment)
    if not ready_prefix:
        conda = find_conda(work_root) or install_miniforge(work_root)
        command = ([conda, "env", "update", "--prefix", str(prefix), "--file", str(project_root / "environment.yml"), "--prune"]
                   if python.exists() else
                   [conda, "env", "create", "--prefix", str(prefix), "--file", str(project_root / "environment.yml"), "--yes"])
        print("Preparing the dl_project environment on scratch. This first setup can take several minutes.", flush=True)
        subprocess.run(command, cwd=project_root, env=environment, check=True)
    else:
        print("Reusing the existing scratch environment without updating its package versions.", flush=True)
    ensure_audio_tools(work_root, python_prefix=prefix)
    environment["PATH"] = os.environ["PATH"]
    subprocess.run([str(python), "-m", "pip", "check"], env=environment, check=True)
    display_name = "Python (dl_project - ICE)" if on_pace() else "Python (dl_project)"
    subprocess.run([str(python), "-m", "ipykernel", "install", "--user", "--name", "dl_project",
                    "--display-name", display_name,
                    "--env", "PYTHONNOUSERSITE", "1", "--env", "PYTHONPATH", "",
                    "--env", "PYTHONHOME", "", "--env", "PYTHONUSERBASE", "",
                    "--env", "PATH", environment["PATH"]],
                   env=environment, check=True)
    return {"ready": False, "installed": True, "python": str(python), "kernel_name": "dl_project",
            "message": f"Setup finished. Select '{display_name}' from Jupyter's kernel menu, "
                       "then rerun the notebook from the top. No terminal commands are needed."}


def _prefix_problems(python, project_root, environment):
    probe = ("import json,sys; sys.path.insert(0,sys.argv[1]); "
             "from notebook_setup import compatible_current_kernel; "
             "print(json.dumps(compatible_current_kernel()))")
    try:
        result = subprocess.run([str(python), "-c", probe, str(project_root)], env=environment,
                                capture_output=True, text=True, check=True)
        return json.loads(result.stdout)
    except (subprocess.CalledProcessError, json.JSONDecodeError, OSError):
        return ["Existing scratch environment needs repair"]
