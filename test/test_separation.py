"""Separation engine, permutation alignment and the main-voice pick (no weights, no torch).

The engine runs against a stand-in for the onnxruntime session, so the sliding window, the
crossfade and the alignment are tested on their own arithmetic.
"""
from __future__ import annotations

import sys

import numpy as np
import pytest

from audiosronnx import (
    available_separators,
    get_engine,
    load_denoise,
    load_separate,
    load_sr,
    main_voice,
)
from audiosronnx.engines.mossformer2ss import _OVERLAP, _SR, _WINDOW, MossFormer2SSAdapter
from audiosronnx.separation import best_permutation


def _t(n, rate=_SR):
    return np.arange(n, dtype=np.float64) / rate


class _Session:
    """Stands in for ``ort.InferenceSession``; ``split`` maps one window to two sources."""

    def __init__(self, split):
        self.split = split
        self.calls = 0

    def run(self, _outputs, feed):
        mix = feed["mix"]
        assert mix.shape == (1, _WINDOW)
        sources = self.split(mix[0].astype(np.float64), self.calls)
        self.calls += 1
        return [np.stack(sources)[None].astype(np.float32)]


def _engine(split, **kw):
    eng = MossFormer2SSAdapter(**kw)
    eng._sess = _Session(split)
    return eng


def _band_split(swap_odd):
    """Low band and high band of the window; optionally in swapped order on odd calls."""
    def split(window, call):
        spec = np.fft.rfft(window)
        cut = int(1000 * window.size / _SR)
        low, high = spec.copy(), spec.copy()
        low[cut:] = 0
        high[:cut] = 0
        pair = [np.fft.irfft(low, window.size), np.fft.irfft(high, window.size)]
        return pair[::-1] if swap_odd and call % 2 else pair
    return split


def _two_voices(n):
    t = _t(n)
    return 0.3 * np.sin(2 * np.pi * 300 * t), 0.2 * np.sin(2 * np.pi * 3000 * t)


def _corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


# --------------------------------------------------------------------------- #
# Windowing
# --------------------------------------------------------------------------- #
def test_identity_graph_is_restored_exactly_across_windows():
    n = _WINDOW * 3 + 4321                    # four windows, the last one short
    x = (0.4 * np.random.RandomState(0).randn(n)).astype(np.float32)
    eng = _engine(lambda w, call: [w, w])
    (a, b), rate = eng.separate(x, _SR)
    assert rate == _SR and a.size == b.size == n
    np.testing.assert_allclose(a, x, atol=2e-6)
    np.testing.assert_allclose(b, x, atol=2e-6)
    assert eng._sess.calls == 4


def test_input_that_ends_on_a_window_edge_runs_no_extra_window():
    stride = _WINDOW - _OVERLAP
    for n, windows in ((_WINDOW, 1), (_WINDOW + stride, 2), (_WINDOW + stride + 1, 3)):
        eng = _engine(lambda w, call: [w, w])
        eng.separate((0.4 * np.random.RandomState(4).randn(n)).astype(np.float32), _SR)
        assert eng._sess.calls == windows, n


def test_overlap_is_a_linear_crossfade_between_windows():
    """Window k outputs the constant k + 1, so the overlap must ramp linearly from 1 to 2."""
    stride = _WINDOW - _OVERLAP
    n = _WINDOW + stride
    eng = _engine(lambda w, call: [np.full(w.size, call + 1.0)] * 2)
    (a, _), _ = eng.separate(np.full(n, 0.5, dtype=np.float32), _SR)
    blend = 1.0 + np.linspace(0.0, 1.0, _OVERLAP)
    expected = np.concatenate([np.ones(stride), blend, np.full(n - _WINDOW, 2.0)])
    expected *= 0.5 / np.sqrt(np.mean(expected ** 2))     # the engine scales to the input RMS
    np.testing.assert_allclose(a, expected, rtol=1e-5, atol=1e-6)


def test_short_input_uses_one_window_and_keeps_its_length():
    x = (0.4 * np.random.RandomState(1).randn(5000)).astype(np.float32)
    eng = _engine(lambda w, call: [w, 0.5 * w])
    (a, b), _ = eng.separate(x, _SR)
    assert a.size == b.size == 5000 and eng._sess.calls == 1
    np.testing.assert_allclose(a, x, atol=2e-6)


def test_foreign_rate_is_resampled_to_16k():
    x = (0.3 * np.sin(2 * np.pi * 300 * _t(48000, 48000))).astype(np.float32)
    (a, _), rate = _engine(lambda w, call: [w, w]).separate(x, 48000)
    assert rate == _SR and a.size == 16000


def test_silence_and_empty_input():
    eng = _engine(lambda w, call: [w, w])
    (a, b), _ = eng.separate(np.zeros(20000, dtype=np.float32), _SR)
    assert a.size == 20000 and not a.any() and not b.any()
    (a, b), _ = eng.separate(np.zeros(0, dtype=np.float32), _SR)
    assert a.size == b.size == 0


# --------------------------------------------------------------------------- #
# Permutation alignment
# --------------------------------------------------------------------------- #
def test_best_permutation_swaps_a_swapped_pair():
    low, high = _two_voices(_OVERLAP)
    reference = np.stack([low, high])
    assert best_permutation(reference, reference[::-1]) == [1, 0]
    assert best_permutation(reference, reference) == [0, 1]


def test_best_permutation_keeps_order_on_silence():
    assert best_permutation(np.zeros((2, 100)), np.zeros((2, 100))) == [0, 1]


def test_a_graph_that_swaps_its_outputs_on_odd_windows_is_realigned():
    n = _WINDOW * 3
    low, high = _two_voices(n)
    mix = (low + high).astype(np.float32)
    steady, _ = _engine(_band_split(swap_odd=False)).separate(mix, _SR)
    swapped, _ = _engine(_band_split(swap_odd=True)).separate(mix, _SR)
    # independent oracle: the true voices
    for got in (steady, swapped):
        assert _corr(got[0], low) > 0.99
        assert _corr(got[1], high) > 0.99


def test_without_alignment_the_swapping_graph_would_fail(monkeypatch):
    """Guards the test above: with alignment off, source 0 follows the voice that swaps."""
    monkeypatch.setattr("audiosronnx.engines.mossformer2ss.best_permutation",
                        lambda ref, cur: [0, 1])
    low, high = _two_voices(_WINDOW * 3)
    got, _ = _engine(_band_split(swap_odd=True)).separate((low + high).astype(np.float32), _SR)
    assert _corr(got[0], low) < 0.9


# --------------------------------------------------------------------------- #
# Main voice
# --------------------------------------------------------------------------- #
def _pair():
    t = _t(_SR)
    quiet_low = (0.05 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    loud_high = (0.5 * np.sin(2 * np.pi * 3000 * t)).astype(np.float32)
    return quiet_low, loud_high


class _SpectralEmbedder:
    """Stub embedder: the vector is the share of energy below and above 1 kHz."""

    sample_rate = 8000

    def embed(self, audio, sample_rate):
        assert sample_rate == self.sample_rate
        spec = np.abs(np.fft.rfft(audio)) ** 2
        cut = int(1000 * audio.size / self.sample_rate)
        v = np.array([spec[:cut].sum(), spec[cut:].sum()])
        return (v / np.linalg.norm(v)).astype(np.float32)


def test_main_voice_without_enrollment_is_the_one_with_more_voiced_energy():
    quiet_low, loud_high = _pair()
    assert main_voice([quiet_low, loud_high], _SR) is loud_high
    assert main_voice([loud_high, quiet_low], _SR) is loud_high


def test_voiced_energy_ignores_a_long_quiet_hiss():
    t = _t(_SR * 4)
    burst = np.zeros(t.size, dtype=np.float32)
    burst[:8000] = 0.5 * np.sin(2 * np.pi * 300 * t[:8000])
    hiss = (0.01 * np.random.RandomState(3).randn(t.size)).astype(np.float32)
    assert main_voice([hiss, burst], _SR) is burst


def test_main_voice_with_enrollment_follows_the_speaker_vector():
    quiet_low, loud_high = _pair()
    enrolled_low = (0.3 * np.sin(2 * np.pi * 400 * _t(_SR))).astype(np.float32)
    picked = main_voice([quiet_low, loud_high], _SR, enrolled_low, _SpectralEmbedder())
    assert picked is quiet_low                      # the quieter one, so not the energy pick
    enrolled_high = (0.3 * np.sin(2 * np.pi * 2500 * _t(_SR))).astype(np.float32)
    assert main_voice([quiet_low, loud_high], _SR, enrolled_high, _SpectralEmbedder()) is loud_high


def test_enrollment_path_is_read_from_a_file(tmp_path):
    import soundfile as sf

    quiet_low, loud_high = _pair()
    path = str(tmp_path / "enroll.wav")
    sf.write(path, quiet_low, _SR)
    assert main_voice([loud_high, quiet_low], _SR, path, _SpectralEmbedder()) is quiet_low


def test_speaker_vector_pick_names_the_extra_when_speakeronnx_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "speakeronnx", None)
    quiet_low, loud_high = _pair()
    with pytest.raises(ImportError, match=r"audiosronnx\[speaker\]"):
        main_voice([quiet_low, loud_high], _SR, quiet_low)


def test_main_voice_needs_a_source():
    with pytest.raises(ValueError):
        main_voice([], _SR)


def test_engine_option_returns_one_array():
    low, high = _two_voices(_WINDOW * 2)
    mix = (low + high).astype(np.float32)
    eng = _engine(_band_split(swap_odd=False), main_voice=True)
    voice, rate = eng.separate(mix, _SR)
    assert isinstance(voice, np.ndarray) and voice.ndim == 1 and rate == _SR
    assert _corr(voice, low) > 0.99                 # the 300 Hz voice has the larger energy


# --------------------------------------------------------------------------- #
# Registry and loading
# --------------------------------------------------------------------------- #
def test_engine_is_registered_as_a_separator():
    entry = get_engine("mossformer2ss")
    assert entry.kind == "separate" and entry.license == "Apache-2.0"
    assert available_separators() == ["mossformer2ss"]


def test_loaders_keep_the_kinds_apart():
    assert isinstance(load_separate(), MossFormer2SSAdapter)
    with pytest.raises(ValueError):
        load_separate("lavasr")
    with pytest.raises(ValueError):
        load_denoise("mossformer2ss")
    with pytest.raises(ValueError):
        load_sr("mossformer2ss")


def test_unpublished_weights_give_a_clear_error():
    with pytest.raises(FileNotFoundError, match="onnx_path"):
        load_separate()._ensure_models()
