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

    monkeypatch.setattr(metadenoiser, "resolve", offline)
    with pytest.raises(LocalEntryNotFoundError):
        metadenoiser.MetaDenoiserAdapter()._ensure_models()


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
    with open(download_url(server.url, str(tmp_path)), "rb") as f:
        assert f.read() == PAYLOAD


def test_a_complete_download_is_fetched_once(tmp_path, server):
    path = resolve(server.url, cache_dir=str(tmp_path))
    assert resolve(server.url, cache_dir=str(tmp_path)) == path
    assert os.path.basename(path) == "m.onnx"
    assert _files(tmp_path) == ["m.onnx"]
    assert len(server.requests) == 1


@pytest.mark.xfail(strict=True, reason="an empty file passes for a cached model")
def test_an_empty_cached_file_is_downloaded_again(tmp_path, server):
    path = download_url(server.url, str(tmp_path))
    open(path, "wb").close()  # what a cut connection left when the response went straight to the path
    with open(download_url(server.url, str(tmp_path)), "rb") as f:
        assert f.read() == PAYLOAD
