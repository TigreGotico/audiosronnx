"""Shared pytest fixtures and helpers."""
from __future__ import annotations

import os

import numpy as np
import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

RESOURCES = os.path.join(os.path.dirname(__file__), "resources")
SPEECH_16K = os.path.join(RESOURCES, "speech16k.wav")
SPEECH_8K = os.path.join(RESOURCES, "speech8k.wav")


@pytest.fixture
def speech16k_path() -> str:
    return SPEECH_16K


@pytest.fixture
def speech8k_path() -> str:
    return SPEECH_8K


@pytest.fixture
def sine_16k() -> np.ndarray:
    """1 second of a 300 Hz sine at 16 kHz, mono float32."""
    t = np.arange(16000, dtype=np.float32) / 16000.0
    return (0.3 * np.sin(2 * np.pi * 300.0 * t)).astype(np.float32)


@pytest.fixture
def load_engine():
    """Return the :func:`load_engine_or_skip` helper for end-to-end tests."""
    return load_engine_or_skip


def load_engine_or_skip(engine: str, **kwargs):
    """Load a real engine, downloading weights; skip the test if the Hub cannot be reached.

    ``huggingface_hub`` raises ``LocalEntryNotFoundError`` for a file that is neither in
    the cache nor reachable. Every other error fails the test.
    """
    from audiosronnx import load_sr

    try:
        model = load_sr(engine, **kwargs)
        # force the (lazy) model download / session creation now
        model._ensure_models()
        return model
    except LocalEntryNotFoundError as exc:
        pytest.skip(f"weights for engine {engine!r} unavailable: {exc}")
