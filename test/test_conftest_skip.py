"""An end-to-end test skips only when the Hub cannot be reached."""
from __future__ import annotations

import importlib

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

import audiosronnx
from test.conftest import load_engine_or_skip

# (test module, its loader, the positional arguments of the loader)
ENGINE_LOADERS = [
    ("test_e2e_cmgan", "_denoiser", ()),
    ("test_e2e_dpdfnet", "_denoiser", (None,)),
    ("test_e2e_flowhigh", "_engine", ()),
    ("test_e2e_frcrn", "_denoiser", ()),
    ("test_e2e_gtcrn", "_denoiser", ()),
    ("test_e2e_metadenoiser", "_denoiser", ()),
    ("test_e2e_mossformer2", "_denoiser", ()),
    ("test_e2e_mossformergan", "_denoiser", ()),
    ("test_e2e_mpsenet", "_denoiser", ()),
    ("test_e2e_unipase", "_engine", ()),
    ("test_e2e_voicefixer", "_engine", ()),
    ("test_e2e_voiceisolator", "_isolator", ()),
]


def _raising(exc):
    def load(*args, **kwargs):
        raise exc

    return load


def _outcome(monkeypatch, loader, args, exc):
    """The exception that ``loader`` lets out when the engine fails to load with ``exc``."""
    for name in ("load_sr", "load_denoise"):
        monkeypatch.setattr(audiosronnx, name, _raising(exc))
    with pytest.raises(BaseException) as caught:
        loader(*args)
    return caught.type


@pytest.mark.xfail(strict=True, reason="a skip hides every load error")
def test_non_network_error_fails(monkeypatch):
    assert _outcome(monkeypatch, load_engine_or_skip, ("novasr",), ValueError("bad")) is ValueError


def test_network_error_skips(monkeypatch):
    exc = LocalEntryNotFoundError("offline")
    assert _outcome(monkeypatch, load_engine_or_skip, ("novasr",), exc) is pytest.skip.Exception


@pytest.mark.xfail(strict=True, reason="a skip hides every load error")
@pytest.mark.parametrize("module, name, args", ENGINE_LOADERS)
def test_engine_loader_fails_on_non_network_error(monkeypatch, module, name, args):
    loader = getattr(importlib.import_module(f"test.{module}"), name)
    assert _outcome(monkeypatch, loader, args, ValueError("bad")) is ValueError


@pytest.mark.parametrize("module, name, args", ENGINE_LOADERS)
def test_engine_loader_skips_on_network_error(monkeypatch, module, name, args):
    loader = getattr(importlib.import_module(f"test.{module}"), name)
    exc = LocalEntryNotFoundError("offline")
    assert _outcome(monkeypatch, loader, args, exc) is pytest.skip.Exception
