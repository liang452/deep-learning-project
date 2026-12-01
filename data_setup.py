"""Public dataset downloads and selective extraction for milestone.ipynb."""

from __future__ import annotations

import hashlib
import gzip
import http.client
import shutil
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from tqdm.auto import tqdm


HQ_URL = "https://zenodo.org/records/3338373/files/musdb18hq.zip?download=1"
HQ_MD5 = "12d4f2ecd55245a4688754dd76363103"
MUSAN_URL = "https://www.openslr.org/resources/17/musan.tar.gz"


def validation_names():
    """Read the pinned MUSDB split without importing its FFmpeg-based readers."""
    from importlib.metadata import distribution
    import yaml

    # Importing musdb eagerly imports stempeg, which requires external FFmpeg
    # tools. This project reads HQ WAVs with soundfile and only needs this YAML.
    config = Path(distribution("musdb").locate_file("musdb/configs/mus.yaml"))
    names = sorted(yaml.safe_load(config.read_text())["validation_tracks"])
    if len(names) != 14:
        raise ValueError(f"Expected 14 validation songs, found {len(names)}")
    return names


def download(url, destination, md5=None, retries=5):
    """Stream to .part, resume HTTP byte ranges, and rename only when complete.

    A server ignoring Range restarts the transfer rather than corrupting it.
    Re-running the cell resumes interrupted downloads. MUSDB's published MD5
    is checked; MUSAN is checked by gzip CRC during extraction.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if md5:
            _check_md5(destination, md5)
        return destination
    partial = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(retries):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": "OpenUnmixMilestone/1.0", "Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as response:
                resumed = response.status == 206
                if resumed and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("Server returned an unexpected byte range")
                if not resumed:
                    offset = 0
                length = response.headers.get("Content-Length")
                total = offset + int(length) if length is not None else None
                with partial.open("ab" if resumed else "wb") as out, tqdm(
                    total=total, initial=offset, unit="B", unit_scale=True, desc=destination.name
                ) as progress:
                    while block := response.read(1024 * 1024):
                        out.write(block)
                        progress.update(len(block))
                if total is not None and partial.stat().st_size != total:
                    raise OSError("Incomplete download")
            if md5:
                _check_md5(partial, md5)
            partial.replace(destination)
            return destination
        except urllib.error.HTTPError as error:
            # An interrupted transfer can leave a complete .part file just
            # before its final rename. A matching 416 total confirms its size.
            if (error.code == 416 and offset > 0
                    and error.headers.get("Content-Range") == f"bytes */{offset}"):
                if md5:
                    _check_md5(partial, md5)
                partial.replace(destination)
                return destination
            if attempt == retries - 1:
                raise
            time.sleep(min(2 ** attempt, 10))
        except (OSError, urllib.error.URLError, http.client.IncompleteRead):
            if attempt == retries - 1:
                raise
            time.sleep(min(2 ** attempt, 10))
    raise RuntimeError("Download did not complete")


def _check_md5(path, expected):
    digest = hashlib.md5()
    with Path(path).open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path}. Remove this archive and download again.")


def _write_member(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    with source, partial.open("wb") as out:
        shutil.copyfileobj(source, out, length=1024 * 1024)
    partial.replace(destination)


def extract_hq(archive, root, names):
    """Only extract the five WAVs per validation song, never test songs."""
    wanted = {f"train/{name}/{stem}.wav" for name in names
              for stem in ("mixture", "vocals", "bass", "drums", "other")}
    found = set()
    with zipfile.ZipFile(archive) as zipped:
        for member in tqdm(zipped.infolist(), desc="Extract validation WAVs"):
            parts = PurePosixPath(member.filename).parts
            # Some archives wrap train/ and test/ in a root directory.
            for i, part in enumerate(parts):
                relative = "/".join(parts[i:])
                if part == "train" and relative in wanted:
                    found.add(relative)
                    target = Path(root) / relative
                    if not target.exists() or target.stat().st_size != member.file_size:
                        _write_member(zipped.open(member), target)
                    break
    if found != wanted:
        raise ValueError(f"Archive is missing validation WAVs: {sorted(wanted - found)}")


def extract_noise(archive, root):
    """Only regular files beneath musan/noise; do not extract speech or music."""
    count = 0
    with gzip.open(archive, "rb") as decompressed, tarfile.open(fileobj=decompressed, mode="r|") as tar:
        for member in tar:
            parts = PurePosixPath(member.name).parts
            if (member.isfile() and parts[:2] == ("musan", "noise")
                    and ".." not in parts and not member.name.startswith("/")):
                target = Path(root).joinpath(*parts[2:])
                if not target.exists() or target.stat().st_size != member.size:
                    _write_member(tar.extractfile(member), target)
                count += member.name.lower().endswith(".wav")
        # tar ends at its own zero blocks. Drain gzip to verify the CRC/footer
        # too, including when tar's parser has stopped before compressed EOF.
        while decompressed.read(1024 * 1024):
            pass
    if count == 0:
        raise ValueError("No noise WAV files found in MUSAN archive")


def prepare_datasets(data_dir="data", allow_download=False, keep_archives=True):
    """Return portable dataset paths; downloads require an explicit notebook setting."""
    data_dir = Path(data_dir)
    hq, noise = data_dir / "musdb18-hq", data_dir / "musan" / "noise"
    names = validation_names()
    complete_hq = all((hq / "train" / name / f"{stem}.wav").is_file()
                      for name in names for stem in ("mixture", "vocals", "bass", "drums", "other"))
    complete_noise = (noise / ".extraction_complete").is_file()
    if not allow_download:
        if not complete_hq or not list(noise.rglob("*.wav")):
            raise FileNotFoundError(
                "Datasets are missing. Set DOWNLOAD_DATA = True in the notebook, "
                "or place MUSDB18-HQ under data/musdb18-hq and MUSAN noise under data/musan/noise."
            )
        return hq, noise
    print("Official archives: MUSDB18-HQ ~22.7 GB; MUSAN ~11 GB. "
          "Only validation stems and noise are extracted. Allow ~45 GB free for archives + extraction.")
    for ready, url, name, checksum, extractor, root in [
        (complete_hq, HQ_URL, "musdb18hq.zip", HQ_MD5, lambda a, r: extract_hq(a, r, names), hq),
        (complete_noise, MUSAN_URL, "musan.tar.gz", None, extract_noise, noise),
    ]:
        if not ready:
            archive = download(url, data_dir / "archives" / name, md5=checksum)
            extractor(archive, root)
            if name == "musan.tar.gz":
                (noise / ".extraction_complete").touch()
            if not keep_archives:
                archive.unlink()
    return hq, noise
