"""Bandwidth of a clip, measured from its spectrum."""
from __future__ import annotations

import numpy as np


def measured_bandwidth(audio: np.ndarray, sample_rate: int, depth_db: float = 60.0) -> float:
    """Highest frequency within ``depth_db`` of the spectral peak, in Hz.

    The level of a bin is its k-th largest value over 32 ms Hann frames, with k
    5 % of the frames, from 1 to 8. A few click frames do not set the band edge,
    and brief speech in a long quiet clip still does. Silence gives the Nyquist
    frequency.
    """
    from scipy import signal

    frame = min(len(audio), int(0.032 * sample_rate))
    freqs, _, power = signal.spectrogram(
        audio, sample_rate, window="hann", nperseg=frame, noverlap=frame // 2
    )
    k = min(8, max(1, power.shape[1] // 20))
    level = np.sort(power, axis=1)[:, -k]
    if level.max() <= 0:
        return sample_rate / 2.0
    return float(freqs[level > level.max() * 10 ** (-depth_db / 10)][-1])
