"""voicefixer against what upstream VoiceFixer gives: front end, output level, alignment.

``fixtures/generate_voicefixer_reference.py`` writes the reference from the upstream code.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from audiosronnx import load_denoise
from audiosronnx.engines.voicefixer import (
    _HF_REPO,
    _HF_REVISION,
    _SR,
    VoiceFixerAdapter,
)
from audiosronnx.resolver import resolve

REFERENCE = np.load(Path(__file__).parent / "fixtures" / "voicefixer_reference.npz")
CLIP = REFERENCE["clip"].astype(np.float32) / 32768.0
ATOL = 0.02


def _weights(name):
    try:
        return resolve(name, hf_repo=_HF_REPO, revision=_HF_REVISION)
    except LocalEntryNotFoundError as exc:
        pytest.skip(f"voicefixer weights unavailable: {exc}")


@pytest.mark.xfail(strict=True, reason="not as upstream or not aligned on the input")
def test_front_end_gives_the_mel_that_upstream_gives_its_network():
    engine = VoiceFixerAdapter()
    engine._mel_fb = np.load(_weights("mel_filters.npy"))
    mel = engine._log_mel(CLIP)[0, 0]

    def as_the_network_reads_it(magnitudes):  # upstream's to_log
        return np.log10(np.maximum(magnitudes, 1e-8))

    np.testing.assert_allclose(as_the_network_reads_it(mel),
                               as_the_network_reads_it(REFERENCE["mel"]), atol=2e-3)


def _fake(monkeypatch, gains):
    """An engine whose n-th window comes back ``gains[n]`` times as loud."""
    engine = VoiceFixerAdapter()
    left = list(gains)
    monkeypatch.setattr(engine, "_ensure_models", lambda: None)
    monkeypatch.setattr(engine, "_restore_window", lambda chunk: chunk * left.pop(0))
    return engine


def _tone(seconds, level):
    return (level * np.sin(2 * np.pi * 100 * np.arange(int(seconds * _SR)) / _SR)).astype(np.float32)


@pytest.mark.xfail(strict=True, reason="not as upstream or not aligned on the input")
@pytest.mark.parametrize("seconds, gains", [(1, [2.0]), (7, [2.0, 2.0])])
def test_output_over_full_scale_is_divided_by_its_peak(monkeypatch, seconds, gains):
    x = _tone(seconds, 0.8)
    out, _ = _fake(monkeypatch, gains).denoise(x, _SR)
    np.testing.assert_allclose(out, x / 0.8, atol=1e-6)


@pytest.mark.xfail(strict=True, reason="not as upstream or not aligned on the input")
def test_the_whole_clip_is_scaled_once(monkeypatch):
    x = _tone(7, 0.5)
    out, _ = _fake(monkeypatch, [1.0, 4.0]).denoise(x, _SR)
    # the first window alone holds the first second: it takes the same factor, 1 / 2
    np.testing.assert_allclose(out[:_SR], x[:_SR] / 2.0, atol=1e-6)


def test_output_under_full_scale_is_left_as_it_is(monkeypatch):
    x = _tone(1, 0.4)
    out, _ = _fake(monkeypatch, [2.0]).denoise(x, _SR)
    np.testing.assert_allclose(out, 2.0 * x, atol=1e-6)


@pytest.mark.xfail(strict=True, reason="not as upstream or not aligned on the input")
def test_the_first_1024_samples_of_the_vocoder_are_dropped():
    """The vocoder is late by about half of the STFT window, measured against the input."""
    class Graph:
        def __init__(self, out):
            self.run = lambda *_: [out]

    engine = VoiceFixerAdapter()
    engine._mel_fb = np.zeros((1025, 128))
    engine._analysis = Graph(np.zeros((1, 1, 501, 128), np.float32))
    engine._vocoder = Graph(np.arange(506 * 441, dtype=np.float32)[None, None])
    np.testing.assert_array_equal(engine._restore_window(_tone(1, 0.1)),
                                  np.arange(1024, 1024 + _SR))


@pytest.mark.xfail(strict=True, reason="not as upstream or not aligned on the input")
def test_real_graphs_match_upstream_once_the_two_trims_are_lined_up():
    """Upstream drops half of the vocoder excess at the start; this engine drops 1024."""
    _weights("analysis.onnx"), _weights("vocoder.onnx")
    out, _ = load_denoise("voicefixer").denoise(np.tile(CLIP, 5)[:220500], _SR)
    upstream = REFERENCE["output"].astype(np.float32) / 32767.0
    later = int(REFERENCE["excess"]) // 2 - 1024
    np.testing.assert_allclose(out[_SR + later:2 * _SR + later], upstream, atol=ATOL)
