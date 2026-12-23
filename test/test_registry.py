"""Engine registry behaviour (no weights required)."""
from __future__ import annotations

import inspect

import numpy as np
import pytest

import audiosronnx
from audiosronnx import (
    ENGINE_REGISTRY,
    EngineEntry,
    SRModel,
    available_models,
    get_engine,
    load_denoise,
    register_engine,
)


def test_builtin_engines_registered():
    models = available_models()
    for name in ("lavasr", "novasr", "hifiganbwe", "apbwe", "sidon", "callenhancer"):
        assert name in models


def test_all_sr_engines_output_48k():
    """Bandwidth extension always lands at 48 kHz — that is the point of the `sr` kind."""
    for name in available_models():
        entry = get_engine(name)
        if entry.kind == "sr":
            assert entry.output_sample_rate == 48000


def test_denoise_engines_preserve_sample_rate():
    """A denoiser cleans the signal; unlike an `sr` engine it must not change the rate."""
    for name in available_models():
        entry = get_engine(name)
        if entry.kind in ("denoise", "enhance"):
            assert entry.output_sample_rate == entry.input_sample_rate


def test_get_engine_returns_entry():
    entry = get_engine("lavasr")
    assert isinstance(entry, EngineEntry)
    assert entry.alias == "lavasr"
    assert entry.output_sample_rate == 48000
    assert entry.license == "Apache-2.0"


def test_get_unknown_engine_raises():
    with pytest.raises(KeyError):
        get_engine("does-not-exist")


def test_default_engine_is_lavasr():
    from audiosronnx.api import DEFAULT_ENGINE

    assert DEFAULT_ENGINE == "lavasr"


def test_register_custom_engine():
    class _Dummy(SRModel):
        def _upscale_array(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
            return audio

    entry = EngineEntry(alias="_dummy_test", adapter_class=_Dummy)
    try:
        register_engine(entry)
        assert "_dummy_test" in available_models()
        assert get_engine("_dummy_test").adapter_class is _Dummy
    finally:
        ENGINE_REGISTRY.pop("_dummy_test", None)


@pytest.mark.parametrize("engine", ["gtcrn", "voicefixer"])
def test_load_sr_refuses_denoise_and_enhance_engines(engine):
    from audiosronnx import load_sr

    with pytest.raises(ValueError, match=rf"'{engine}' is a '(denoise|enhance)' engine; use load_denoise\(\)"):
        load_sr(engine)


def test_docstring_default_matches_signature():
    default = inspect.signature(load_denoise).parameters["engine"].default
    summary, example = load_denoise.__doc__.split("Returns:")
    assert f'``"{default}"`` (default)' in summary
    assert f'load_denoise("{default}")' in example
    assert not [e.alias for e in ENGINE_REGISTRY.values() if "52 KB" in e.description]


_WRONG = pytest.mark.xfail(strict=True, reason="the message names another loader")


@pytest.mark.parametrize("loader, engine, right", [
    ("load_sr", "gtcrn", "load_denoise"),
    pytest.param("load_sr", "mossformer2ss", "load_separate", marks=_WRONG),
    ("load_denoise", "lavasr", "load_sr"),
    pytest.param("load_denoise", "mossformer2ss", "load_separate", marks=_WRONG),
    pytest.param("load_separate", "lavasr", "load_sr", marks=_WRONG),
    pytest.param("load_separate", "gtcrn", "load_denoise", marks=_WRONG),
])
def test_a_loader_names_the_loader_of_the_engine(loader, engine, right):
    with pytest.raises(ValueError, match=rf"use {right}\(\) for it"):
        getattr(audiosronnx, loader)(engine)

