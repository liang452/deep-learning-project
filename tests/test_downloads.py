import hashlib
import io
import sys
import urllib.error

import pytest

import data_setup


def test_validation_split_does_not_import_ffmpeg_based_audio_readers(monkeypatch):
    monkeypatch.setenv("PATH", "")
    monkeypatch.setitem(sys.modules, "musdb", None)
    monkeypatch.setitem(sys.modules, "stempeg", None)
    names = data_setup.validation_names()
    assert len(names) == 14
    assert names == sorted(set(names))


class Response(io.BytesIO):
    def __init__(self, data, status, headers):
        super().__init__(data)
        self.status = status
        self.headers = headers


@pytest.mark.parametrize("supports_ranges", [True, False])
def test_resume_or_restart_when_server_ignores_range(tmp_path, monkeypatch, supports_ranges):
    data = b"complete archive bytes"
    destination = tmp_path / "file.zip"
    destination.with_suffix(".zip.part").write_bytes(data[:8])

    def open_response(request, timeout):
        assert request.get_header("Range") == "bytes=8-"
        if supports_ranges:
            return Response(data[8:], 206, {"Content-Length": str(len(data) - 8),
                                             "Content-Range": f"bytes 8-{len(data) - 1}/{len(data)}"})
        return Response(data, 200, {"Content-Length": str(len(data))})

    monkeypatch.setattr(data_setup.urllib.request, "urlopen", open_response)
    data_setup.download("https://example.org/archive", destination, md5=hashlib.md5(data).hexdigest())
    assert destination.read_bytes() == data
    assert not destination.with_suffix(".zip.part").exists()


def test_completed_partial_handles_range_not_satisfiable(tmp_path, monkeypatch):
    destination = tmp_path / "file.zip"
    data = b"archive"
    destination.with_suffix(".zip.part").write_bytes(data)

    def response(*args, **kwargs):
        raise urllib.error.HTTPError("https://example.org", 416, "complete", {"Content-Range": f"bytes */{len(data)}"}, None)

    monkeypatch.setattr(data_setup.urllib.request, "urlopen", response)
    data_setup.download("https://example.org/archive", destination, md5=hashlib.md5(data).hexdigest())
    assert destination.read_bytes() == data


def test_corrupt_download_is_not_promoted(tmp_path, monkeypatch):
    destination = tmp_path / "file.zip"
    monkeypatch.setattr(data_setup.urllib.request, "urlopen", lambda *a, **k: Response(b"bad", 200, {"Content-Length": "3"}))
    with pytest.raises(ValueError, match="Checksum mismatch"):
        data_setup.download("https://example.org/archive", destination, md5="0" * 32)
    assert not destination.exists()
