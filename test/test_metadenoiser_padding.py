"""The window that a short clip is padded to. No weights."""
from __future__ import annotations

import numpy as np
import pytest

from audiosronnx.engines.metadenoiser import MetaDenoiserAdapter


class _Recorder:
    """Stands for the ONNX session: keeps what it reads and returns it unchanged."""

    def run(self, _, feeds):
        self.noisy = feeds["noisy"][0, 0]
        return [feeds["noisy"]]


@pytest.mark.parametrize("seconds", [0.5, 1, 3, 9.9])
def test_a_short_clip_keeps_its_standard_deviation_in_the_window(seconds):
    """The graph divides by the standard deviation of the window; upstream by that of the clip."""
    n = int(seconds * 16000)
    clip = (0.1 * np.random.default_rng(0).standard_normal(n) + 0.01).astype(np.float32)
    model = MetaDenoiserAdapter()
    model._sess = _Recorder()
    out, _ = model.denoise(clip, 16000)

    window = model._sess.noisy
    assert window.size == 160000
    assert np.array_equal(out, clip)
    # zeros after the clip for longer than the look-ahead of the network
    assert np.array_equal(window[:n], clip) and not window[n:n + 1024].any()
    # from 158975 samples up there is no room for a tone, and the level is up to 0.03 dB low
    assert np.std(window, ddof=1) == pytest.approx(np.std(clip, ddof=1), rel=1e-4)
