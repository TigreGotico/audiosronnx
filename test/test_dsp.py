"""Pure-numpy DSP helpers: kaiser resampling and torch-faithful STFT/ISTFT."""
from __future__ import annotations

import numpy as np

from audiosronnx._kaiser import kaiser_resample
from audiosronnx._stft import istft, stft


def test_kaiser_resample_length():
    x = np.random.randn(8000).astype(np.float32)
    y = kaiser_resample(x, 8000, 48000)
    assert abs(len(y) - 48000) <= 8
    assert y.dtype == np.float32


def test_kaiser_resample_noop():
    x = np.ones(100, dtype=np.float32)
    assert np.array_equal(kaiser_resample(x, 16000, 16000), x)


def test_kaiser_resample_preserves_tone():
    # a 1 kHz tone at 16 kHz, upsampled to 48 kHz, should stay a ~1 kHz tone
    t = np.arange(16000) / 16000.0
    x = np.sin(2 * np.pi * 1000 * t).astype(np.float32)
    y = kaiser_resample(x, 16000, 48000)
    spec = np.abs(np.fft.rfft(y))
    freqs = np.fft.rfftfreq(len(y), 1 / 48000)
    assert abs(freqs[int(np.argmax(spec))] - 1000) < 30


def test_stft_shape():
    x = np.random.randn(8000).astype(np.float32)
    spec = stft(x, 1024, 80, 320)
    assert spec.shape[0] == 1024 // 2 + 1


def test_stft_istft_roundtrip():
    x = (0.2 * np.sin(np.linspace(0, 200, 8000))).astype(np.float32)
    spec = stft(x, 1024, 80, 320)
    y = istft(spec, 1024, 80, 320, length=len(x))
    # ignore edges affected by centre padding
    a, b = 600, len(x) - 600
    assert np.max(np.abs(y[a:b] - x[a:b])) < 1e-3


def _reference_stft(x, n_fft, hop):
    """Unscaled torch.stft convention: zero-padded centre frames, periodic Hann."""
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)
    xp = np.pad(x.astype(np.float64), (n_fft // 2, n_fft // 2))
    n_frames = 1 + (len(xp) - n_fft) // hop
    frames = np.stack([xp[i * hop:i * hop + n_fft] * win for i in range(n_frames)])
    return np.fft.rfft(frames, axis=1).T


def test_lavasr_stft_matches_unscaled_reference():
    from audiosronnx.engines.lavasr import _stft

    t = np.arange(8000)
    x = (0.5 * np.sin(2 * np.pi * 440 * t / 16000)).astype(np.float32)
    ref = _reference_stft(x, 512, 256)
    spec = _stft(x, 16000, 512, 256)
    n = min(ref.shape[1], spec.shape[1])
    assert np.max(np.abs(spec[:, :n] - ref[:, :n])) < 1e-4
    # a 440 Hz tone of amplitude 0.5 peaks at amp * sum(window) / 2
    assert abs(np.abs(spec).max() - 0.5 * 256 / 2) < 1.0


def test_lavasr_istft_inverts_stft():
    from audiosronnx.engines.lavasr import _istft, _stft

    t = np.arange(8000)
    x = (0.5 * np.sin(2 * np.pi * 440 * t / 16000)).astype(np.float32)
    y = _istft(_stft(x, 16000, 512, 256), 16000, 512, 256, len(x))
    assert np.max(np.abs(y[512:-512] - x[512:-512])) < 1e-4
