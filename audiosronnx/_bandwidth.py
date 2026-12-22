"""Bandwidth of a clip, measured from its spectrum."""
from __future__ import annotations

import numpy as np

#: Rumble and mains hum can be louder than the speech, so they do not set the peak.
_LOWEST_HZ = 200
_MAX_K = 8
_BLOCK_FRAMES = 1000


def measured_bandwidth(audio: np.ndarray, sample_rate: int, depth_db: float = 60.0) -> float:
    """Highest frequency within ``depth_db`` of the spectral peak above 200 Hz, in Hz.

    The level of a bin is its k-th largest value over 32 ms Hann frames, with k
    5 % of the frames, from 1 to 8. A few click frames do not set the band edge,
    and brief speech in a long quiet clip still does. Silence gives the Nyquist
    frequency.
    """
    from scipy import signal

    frame = min(len(audio), int(0.032 * sample_rate))
    overlap = frame // 2
    step = _BLOCK_FRAMES * (frame - overlap)
    frames = 0
    top = np.empty((frame // 2 + 1, 0), dtype=np.float32)
    # the spectrogram of a long clip needs hundreds of MB, so take it in blocks
    for start in range(0, len(audio) - frame + 1, step):
        freqs, _, power = signal.spectrogram(
            audio[start:start + step + overlap], sample_rate, window="hann",
            nperseg=frame, noverlap=overlap,
        )
        frames += power.shape[1]
        top = np.sort(np.concatenate([top, power], axis=1), axis=1)[:, -_MAX_K:]
    level = top[:, -min(_MAX_K, max(1, frames // 20))]
    level[freqs < _LOWEST_HZ] = 0
    if level.max() <= 0:
        return sample_rate / 2.0
    return float(freqs[level > level.max() * 10 ** (-depth_db / 10)][-1])
