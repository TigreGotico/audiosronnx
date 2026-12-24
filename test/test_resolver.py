"""Resolver helpers (no network required)."""
from __future__ import annotations

import http.client
import os
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from audiosronnx import resolver
from audiosronnx.engines import metadenoiser
from audiosronnx.resolver import (
    download_url,
    get_cache_dir,
    is_onnx_path,
    is_url,
    resolve,
    xdg_data_home,
)


def test_is_url():
    assert is_url("http://example.com/m.onnx")
    assert is_url("https://example.com/m.onnx")
    assert not is_url("/local/m.onnx")


def test_is_onnx_path():
    assert is_onnx_path("model.onnx")
    assert is_onnx_path("MODEL.ONNX")
    assert not is_onnx_path("model.bin")


def test_cache_dir_created(tmp_path):
    d = get_cache_dir(str(tmp_path / "cache"))
    assert os.path.isdir(d)


def test_xdg_data_home_env(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert xdg_data_home() == str(tmp_path)


def test_resolve_local_onnx(tmp_path):
    p = os.path.join(tmp_path, "m.onnx")
    with open(p, "wb") as f:
        f.write(b"\x00")
    assert resolve(p) == p


def test_resolve_missing_raises():
    with pytest.raises(FileNotFoundError):
        resolve("nonexistent-model.onnx")


def test_metadenoiser_keeps_the_network_error(monkeypatch):
    def offline(*args, **kwargs):
        raise LocalEntryNotFoundError("offline")

    monkeypatch.setattr("audiosronnx.resolver.resolve", offline)
    with pytest.raises(LocalEntryNotFoundError):
        metadenoiser.MetaDenoiserAdapter()._ensure_models()


REV = "0" * 40


def _linked_repo(tmp_path):
    """A cache whose folder for ``org/model`` is a symlink to another place."""
    real = tmp_path / "disk2" / "models--org--model"
    (real / "blobs").mkdir(parents=True)
    (real / "snapshots" / REV).mkdir(parents=True)
    (tmp_path / "hf" / "blobs" / "ab").mkdir(parents=True)
    repo = tmp_path / "hf" / "models--org--model"
    repo.symlink_to(real)
    return repo


def _link_to_the_shared_store(repo):
    """The layout of huggingface_hub: the blob entry is a link, relative to the lexical paths."""
    store = repo.parent / "blobs" / "ab" / "abcd"
    store.write_bytes(b"weights")
    os.symlink(os.path.relpath(store, repo / "blobs"), repo / "blobs" / "etag")
    pointer = repo / "snapshots" / REV / "m.onnx"
    os.symlink("../../blobs/etag", pointer)
    return str(pointer)


@pytest.mark.xfail(strict=True, reason="huggingface_hub leaves a broken link in a linked repo folder")
def test_a_download_into_a_linked_repo_folder_can_be_read(tmp_path, monkeypatch):
    repo = _linked_repo(tmp_path)
    monkeypatch.setattr("huggingface_hub.hf_hub_download",
                        lambda **kwargs: _link_to_the_shared_store(repo))
    with open(resolver.hf_download("org/model", "m.onnx", REV, str(tmp_path)), "rb") as f:
        assert f.read() == b"weights"


@pytest.mark.xfail(strict=True, reason="huggingface_hub leaves a broken link in a linked repo folder")
def test_a_linked_repo_folder_with_a_broken_blob_loads_offline(tmp_path, monkeypatch):
    repo = _linked_repo(tmp_path)
    _link_to_the_shared_store(repo)
    assert not os.path.exists(repo / "snapshots" / REV / "m.onnx")  # the defect
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    with open(resolver.hf_download("org/model", "m.onnx", REV, str(tmp_path)), "rb") as f:
        assert f.read() == b"weights"


@pytest.mark.xfail(strict=True, reason="huggingface_hub leaves a broken link in a linked repo folder")
def test_a_link_that_another_process_replaces_loads(tmp_path, monkeypatch):
    repo = _linked_repo(tmp_path)
    _link_to_the_shared_store(repo)
    blob, readlink = str(repo / "blobs" / "etag"), os.readlink

    def replaced_first(path):
        if path == blob and os.path.islink(path):
            os.remove(path)
            (repo / "blobs" / "etag").write_bytes(b"weights")
        return readlink(path)  # the link is a file now: OSError

    monkeypatch.setattr(os, "readlink", replaced_first)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    with open(resolver.hf_download("org/model", "m.onnx", REV, str(tmp_path)), "rb") as f:
        assert f.read() == b"weights"


@pytest.fixture
def read_only():
    """Take the write permission from folders for one test."""
    folders = []

    def take(*paths):
        for path in paths:
            folders.append(path)
            os.chmod(path, 0o500)

    yield take
    for path in folders:
        os.chmod(path, 0o700)


def test_a_read_only_repo_loads_its_good_file_beside_a_broken_one(tmp_path, monkeypatch, read_only):
    repo = _linked_repo(tmp_path)
    _link_to_the_shared_store(repo)
    (repo / "blobs" / "good").write_bytes(b"other")
    os.symlink("../../blobs/good", repo / "snapshots" / REV / "good.onnx")
    read_only(repo / "blobs", repo / "snapshots" / REV)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    with open(resolver.hf_download("org/model", "good.onnx", REV, str(tmp_path)), "rb") as f:
        assert f.read() == b"other"
    assert os.path.islink(repo / "blobs" / "etag")


def test_a_broken_link_that_cannot_be_repaired_offline_raises_the_hub_error(tmp_path, monkeypatch, read_only):
    repo = _linked_repo(tmp_path)
    _link_to_the_shared_store(repo)
    read_only(repo / "blobs")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    with pytest.raises(LocalEntryNotFoundError):
        resolver.hf_download("org/model", "m.onnx", REV, str(tmp_path))


@pytest.mark.xfail(strict=True, reason="huggingface_hub leaves a broken link in a linked repo folder")
def test_a_repair_that_fails_after_the_download_raises(tmp_path, monkeypatch, read_only):
    repo = _linked_repo(tmp_path)

    def download(**kwargs):
        pointer = _link_to_the_shared_store(repo)
        read_only(repo / "blobs")
        return pointer

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    with pytest.raises(PermissionError):
        resolver.hf_download("org/model", "m.onnx", REV, str(tmp_path))


def test_a_link_to_a_file_outside_the_shared_store_is_left(tmp_path, monkeypatch):
    repo = _linked_repo(tmp_path)
    secret = tmp_path / "hf" / "secret"
    secret.write_bytes(b"secret")
    os.symlink(os.path.relpath(secret, repo / "blobs"), repo / "blobs" / "etag")
    os.symlink("../../blobs/etag", repo / "snapshots" / REV / "m.onnx")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    with pytest.raises(LocalEntryNotFoundError):
        resolver.hf_download("org/model", "m.onnx", REV, str(tmp_path))
    assert os.path.islink(repo / "blobs" / "etag")


@pytest.mark.xfail(strict=True, reason="huggingface_hub leaves a broken link in a linked repo folder")
def test_a_branch_name_finds_the_file_that_needs_the_repair(tmp_path, monkeypatch):
    repo = _linked_repo(tmp_path)
    _link_to_the_shared_store(repo)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(REV)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    with open(resolver.hf_download("org/model", "m.onnx", None, str(tmp_path)), "rb") as f:
        assert f.read() == b"weights"


PAYLOAD = bytes(range(256)) * 5000


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.requests.append(self.path)
        fault = self.server.fault
        body = {None: PAYLOAD, "empty": b""}.get(fault, PAYLOAD[:100_000])
        self.send_response(200)
        self.send_header("Content-Length", str(0 if fault == "empty" else len(PAYLOAD)))
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()
        if fault == "reset":
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\1\0\0\0\0\0\0\0")
            self.connection.close()
        elif fault == "stall":
            self.server.release.wait(30)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    httpd.requests, httpd.fault, httpd.release = [], None, threading.Event()
    httpd.url = f"http://127.0.0.1:{httpd.server_port}/models/m.onnx?download=1"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.release.set()
    httpd.shutdown()
    httpd.server_close()


def _files(folder) -> list[str]:
    return [name for _, _, names in os.walk(folder) for name in names]


@pytest.mark.parametrize("fault", ["short", "reset", "stall", "empty"])
def test_a_failed_download_is_not_cached(tmp_path, monkeypatch, server, fault):
    monkeypatch.setattr(resolver, "TIMEOUT", 0.3)
    server.fault = fault
    with pytest.raises((OSError, http.client.IncompleteRead)):
        download_url(server.url, str(tmp_path))
    assert _files(tmp_path) == []

    server.fault = None
    monkeypatch.undo()  # the retry gets the normal timeout
    with open(download_url(server.url, str(tmp_path)), "rb") as f:
        assert f.read() == PAYLOAD


def test_a_complete_download_is_fetched_once(tmp_path, server):
    path = resolve(server.url, cache_dir=str(tmp_path))
    assert resolve(server.url, cache_dir=str(tmp_path)) == path
    assert os.path.basename(path) == "m.onnx"
    assert _files(tmp_path) == ["m.onnx"]
    assert len(server.requests) == 1


def test_an_empty_cached_file_is_downloaded_again(tmp_path, server):
    path = download_url(server.url, str(tmp_path))
    open(path, "wb").close()  # what a cut connection left when the response went straight to the path
    with open(download_url(server.url, str(tmp_path)), "rb") as f:
        assert f.read() == PAYLOAD
