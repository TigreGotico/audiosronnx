"""End-to-end CallEnhancer restoration + adversarial inputs.

CallEnhancer shares Sidon's numpy SeamlessM4T front-end, which is covered in
``test_e2e_sidon.py``; here the weight-free tests exercise the adapter's own segment
bounds / chunking logic without any ONNX session.

The weight-backed tests share one loaded model. Under CI it has the int8 feature extractor (~580 MB).
Elsewhere it has the default fp32 one (~2.3 GB).
"""
from __future__ import annotations

import os

import numpy as np
import pytest
import soundfile as sf

from audiosronnx.engines.callenhancer import CallEnhancerAdapter
from test.conftest import SPEECH_16K, load_engine_or_skip


# --------------------------------------------------------------------------- #
# Segment bounds (no weights) — always runs.
# --------------------------------------------------------------------------- #
def test_single_pass_by_default():
    model = CallEnhancerAdapter()
    assert model._bounds(16000 * 30) == [(0, 16000 * 30)]


def test_chunking_windows_with_overlap():
    model = CallEnhancerAdapter(chunk_seconds=10.0)  # 10 s windows, 2 s overlap
    n = 16000 * 25
    bounds = model._bounds(n)
    assert len(bounds) > 1
    # windows cover the whole clip and never run past the end
    assert bounds[0][0] == 0
    assert bounds[-1][1] == n
    assert all(0 <= s < e <= n for s, e in bounds)
    # 8 s hop (10 s window - 2 s overlap)
    assert bounds[1][0] == 8 * 16000


def test_short_clip_is_single_pass_even_when_chunking():
    model = CallEnhancerAdapter(chunk_seconds=10.0)
    assert model._bounds(16000) == [(0, 16000)]


@pytest.mark.parametrize("seconds", [1.0, 2.0, 2.01, 3.99])
def test_window_under_four_seconds_is_rejected(seconds):
    with pytest.raises(ValueError, match="chunk_seconds must be 0 or at least 4"):
        CallEnhancerAdapter(chunk_seconds=seconds)


def test_shortest_window_hops_by_half_its_length():
    model = CallEnhancerAdapter(chunk_seconds=4.0)
    assert [s for s, _ in model._bounds(16000 * 60)] == list(range(0, 16000 * 58, 16000 * 2))


@pytest.mark.parametrize("seconds", [-1.0, -0.0001, float("inf"), float("-inf"), float("nan")])
def test_invalid_window_is_a_value_error(seconds):
    with pytest.raises(ValueError, match="chunk_seconds"):
        CallEnhancerAdapter(chunk_seconds=seconds)


@pytest.mark.parametrize("n", [16000 * 9, 16000 * 9 // 2, 16000 * 4 + 1, 16000 * 6])
def test_no_window_lies_inside_the_window_before_it(n):
    bounds = CallEnhancerAdapter(chunk_seconds=4.0)._bounds(n)
    assert bounds[-1][1] == n
    assert all(end > before for (_, before), (_, end) in zip(bounds, bounds[1:]))


def test_seams_keep_the_level(monkeypatch):
    """A segment model that is wrong on windows under 2 s must never be given one."""
    model = CallEnhancerAdapter(chunk_seconds=4.0)
    monkeypatch.setattr(model, "_ensure_models", lambda: None)
    monkeypatch.setattr(
        model, "_restore_segment",
        lambda seg: np.repeat(seg, 3) * (1.0 if seg.size >= 2 * 16000 else 2.0))
    x = np.full(16000 * 9, 0.5, dtype=np.float32)
    out, _ = model.upscale(x, 16000)
    # the output is peak-normalised, so a flat input must give a flat output
    np.testing.assert_allclose(out, 0.97, atol=1e-3)


def _fake_graphs(model, monkeypatch):
    """Stand-ins for the two graphs: 960 samples at 48 kHz for each feature frame."""
    class Graph:
        def __init__(self, run):
            self.run = lambda _, feeds: [run(*feeds.values())]

    monkeypatch.setattr(model, "_ensure_models", lambda: None)
    model._fe = Graph(lambda feats: np.zeros((1, feats.shape[1], 1024), np.float32))
    model._dec = Graph(lambda hidden: np.full((1, 1, 960 * hidden.shape[2]), 0.5, np.float32))


_PARTIAL = pytest.mark.xfail(strict=True, reason="issue 85: a partial frame is dropped")
_OFF_GRID = pytest.mark.xfail(strict=True, reason="issue 85: windows off the feature frame grid")


@pytest.mark.parametrize("n, chunk_seconds", [
    (1, 0), (48000, 0),
    *(pytest.param(*case, marks=_PARTIAL)
      for case in [(1000, 0), (47999, 0), (48001, 0), (48319, 0), (16000 * 9 + 319, 4)])])
def test_output_reaches_the_end_of_the_clip(monkeypatch, n, chunk_seconds):
    model = CallEnhancerAdapter(chunk_seconds=chunk_seconds)
    _fake_graphs(model, monkeypatch)
    out, _ = model.upscale(np.full(n, 0.5, np.float32), 16000)
    np.testing.assert_allclose(out, np.full(3 * n, 0.97), atol=1e-5)


@pytest.mark.parametrize("chunk_seconds", [
    pytest.param(4.01, marks=_OFF_GRID), pytest.param(4.03, marks=_OFF_GRID), 5.0])
def test_chunked_tone_keeps_its_phase(monkeypatch, chunk_seconds):
    """One period of 50 Hz is one feature frame. Each window lays its tone on its own frames."""
    def tone(samples):
        return np.sin(2 * np.pi * 50 * np.arange(samples) / 48000).astype(np.float32)

    model = CallEnhancerAdapter(chunk_seconds=chunk_seconds)
    monkeypatch.setattr(model, "_ensure_models", lambda: None)
    monkeypatch.setattr(model, "_restore_segment", lambda seg: tone(3 * seg.size))
    out, _ = model.upscale(tone(3 * 16000 * 12)[::3], 16000)
    np.testing.assert_allclose(out, 0.97 * tone(3 * 16000 * 12), atol=1e-3)


def test_precision_defaults_to_fp32():
    assert CallEnhancerAdapter()._precision == "fp32"


def test_precision_int8_selectable():
    assert CallEnhancerAdapter(precision="int8")._precision == "int8"


def test_invalid_precision_rejected():
    import pytest

    with pytest.raises(ValueError):
        CallEnhancerAdapter(precision="fp8")


# --------------------------------------------------------------------------- #
# Inference (weights) — skipped when the Hub cannot be reached.
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def engine():
    """One loaded model for the file: int8 feature extractor under CI, fp32 elsewhere."""
    precision = {"precision": "int8"} if os.environ.get("CI") else {}
    return load_engine_or_skip("callenhancer", **precision)


@pytest.fixture(scope="module")
def clip_path(tmp_path_factory):
    """The first second of the 16 kHz speech clip."""
    audio, sr = sf.read(SPEECH_16K, dtype="float32")
    path = tmp_path_factory.mktemp("callenhancer") / "speech1s.wav"
    sf.write(path, audio[:sr], sr)
    return str(path)


@pytest.fixture(scope="module")
def restored(engine, clip_path):
    return engine.upscale(clip_path)


def test_callenhancer_restores_to_48k(restored):
    out, sr = restored
    assert sr == 48000
    assert out.dtype == np.float32
    assert out.size > 0
    assert float(np.max(np.abs(out))) > 1e-3


def test_callenhancer_output_length_tracks_input(restored):
    out, sr = restored
    assert abs(out.size - 48000) <= 960


def test_callenhancer_output_is_peak_normalised(restored):
    out, sr = restored
    # upstream normalises the restored channel to a 0.97 peak
    assert float(np.max(np.abs(out))) <= 0.9701


def test_callenhancer_resamples_8k_input(engine, speech8k_path):
    audio, in_sr = sf.read(speech8k_path, dtype="float32")
    out, sr = engine.upscale(audio[:in_sr], in_sr)
    assert sr == 48000
    assert np.isfinite(out).all()


# --- adversarial: must not crash, must stay finite, must keep the length contract --- #
def test_callenhancer_silence_returns_finite_zeros(engine):
    out, sr = engine.upscale(np.zeros(16000, dtype=np.float32), 16000)
    assert sr == 48000
    assert out.size == 48000
    assert np.isfinite(out).all()
    assert float(np.max(np.abs(out))) == 0.0


def test_callenhancer_empty_input(engine):
    out, sr = engine.upscale(np.zeros(0, dtype=np.float32), 16000)
    assert out.size == 0


def test_callenhancer_single_sample(engine):
    out, sr = engine.upscale(np.array([0.5], dtype=np.float32), 16000)
    assert np.isfinite(out).all()


def test_callenhancer_non_finite_input_raises(engine):
    x = np.array([0.1, np.nan, np.inf, -np.inf] * 4000, dtype=np.float32)
    with pytest.raises(ValueError, match="audio contains NaN/inf"):
        engine.upscale(x, 16000)


def test_callenhancer_extremely_loud_input(engine):
    x = (np.random.RandomState(1).randn(1600) * 1e4).astype(np.float32)
    out, sr = engine.upscale(x, 16000)
    assert np.isfinite(out).all()


def test_callenhancer_multi_window_crossfade(engine):
    """Input longer than one window exercises the crossfade seam."""
    model = CallEnhancerAdapter(chunk_seconds=4.0)  # the shortest window, 2 s hop
    model._fe, model._dec = engine._fe, engine._dec  # the sessions of the loaded model
    n = 16000 * 9 // 2  # 4.5 s
    t = np.arange(n, dtype=np.float32) / 16000.0
    x = (0.2 * np.sin(2 * np.pi * 180.0 * t)).astype(np.float32)
    out, sr = model.upscale(x, 16000)
    assert sr == 48000
    assert np.isfinite(out).all()
    assert abs(out.size - 3 * n) <= 960


def test_callenhancer_seams_keep_the_level(engine):
    """9 s of speech in 4 s windows keeps the level of one pass, second by second."""
    speech, sr = sf.read(SPEECH_16K, dtype="float32")
    x = np.tile(speech, 3)[: sr * 9]
    model = CallEnhancerAdapter(chunk_seconds=4.0)
    model._fe, model._dec = engine._fe, engine._dec
    one_pass, rate = engine.upscale(x, sr)
    chunked, _ = model.upscale(x, sr)

    def levels(y):
        rms = np.sqrt(np.mean(y[: rate * 9].reshape(9, rate) ** 2, axis=1))
        return 20 * np.log10(rms / np.sqrt(np.mean(y ** 2)))

    change = levels(chunked) - levels(one_pass)
    # no second is louder than in one pass; a short window makes a quiet second quieter
    assert change.max() < 3.0 and change.min() > -6.0, change.round(1)


def test_callenhancer_gives_sound_up_to_the_end(engine):
    """A clip that ends in speech, one sample short of a whole feature frame."""
    speech, sr = sf.read(SPEECH_16K, dtype="float32")
    out, _ = engine.upscale(speech[:23999], sr)
    assert out.size == 3 * 23999
    assert np.sqrt(np.mean(out[-957:] ** 2)) > 0.01
