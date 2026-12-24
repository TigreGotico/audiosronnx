"""Windowed-sinc resampling, a pure-numpy port of torchaudio's ``resample``.

Some engines (e.g. HiFi-GAN+) were trained with a specific bandlimited-interpolation
front-end (torchaudio's ``sinc_interp_kaiser`` with ``lowpass_filter_width=16``,
``rolloff=0.945``, ``beta≈14.77``). Reproducing that upsampler exactly — rather than a
generic ``resample_poly`` — keeps the ONNX output faithful to the reference model. This
is a direct numpy transcription of torchaudio's kernel construction and strided
convolution. ``beta=None`` selects the Hann window of torchaudio's ``sinc_interp_hann``.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

#: kernel values that exist at a time, so that a float64 temporary holds at most 2 MiB. The
#: grid of every pair of the common rates fits, and such a pair is one matrix product.
_BLOCK = 1 << 18


def kaiser_resample(
    x: np.ndarray, orig_sr: int, new_sr: int, *,
    lowpass_filter_width: int = 16, rolloff: float = 0.945,
    beta: Optional[float] = 14.769656459379492,
) -> np.ndarray:
    """Resample mono float32 ``x`` from ``orig_sr`` to ``new_sr`` (torchaudio-faithful)."""
    if orig_sr == new_sr or x.size == 0:
        return x.astype(np.float32, copy=False)
    g = math.gcd(int(orig_sr), int(new_sr))
    orig_freq, new_freq = int(orig_sr) // g, int(new_sr) // g
    base_freq = min(orig_freq, new_freq) * rolloff
    width = math.ceil(lowpass_filter_width * orig_freq / base_freq)
    idx = np.arange(-width, width + orig_freq, dtype=np.float64) / orig_freq
    phases = np.arange(0, -new_freq, -1, dtype=np.float64) / new_freq
    scale = base_freq / orig_freq
    length = x.shape[0]
    padded = np.pad(x.astype(np.float32), (width, width + orig_freq))
    K = idx.size
    # strided windows: [num_frames, K] with step = orig_freq
    n_frames = (padded.shape[0] - K) // orig_freq + 1
    windows = np.lib.stride_tricks.as_strided(
        padded, shape=(n_frames, K),
        strides=(padded.strides[0] * orig_freq, padded.strides[0]),
    )
    # one block of phases at a time: the kernel of all phases is large for coprime rates
    out = np.empty((n_frames, new_freq), dtype=np.float32)
    rows = max(1, _BLOCK // K)
    for start in range(0, new_freq, rows):
        t = phases[start:start + rows, None] + idx
        t = t * base_freq
        t = np.clip(t, -lowpass_filter_width, lowpass_filter_width)
        if beta is None:
            window = np.cos(t * math.pi / lowpass_filter_width / 2) ** 2
        else:
            window = np.i0(beta * np.sqrt(1 - (t / lowpass_filter_width) ** 2)) / np.i0(beta)
        t = t * math.pi
        kernel = np.where(t == 0, 1.0, np.sin(t) / np.where(t == 0, 1.0, t))
        kernel = (kernel * window * scale).astype(np.float32)
        out[:, start:start + rows] = windows @ kernel.T
    # interleave the phases row-major
    resampled = out.reshape(-1)
    target_len = int(math.ceil(new_freq * length / orig_freq))
    return np.ascontiguousarray(resampled[:target_len], dtype=np.float32)
