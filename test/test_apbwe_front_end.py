"""The AP-BWE input spectrum against stored upstream values. No weights."""
from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest

from audiosronnx.engines.apbwe import APBWEAdapter

_UPSTREAM = os.path.join(os.path.dirname(__file__), "fixtures", "apbwe_front_end.npz")


class _Recorder:
    """Stands for the ONNX session: keeps the feeds and returns them unchanged."""

    def get_inputs(self):
        return [SimpleNamespace(name="log_amp"), SimpleNamespace(name="pha")]

    def run(self, _, feeds):
        self.feeds = feeds
        return [feeds["log_amp"], feeds["pha"]]


@pytest.mark.xfail(strict=True, reason="apbwe resamples with a narrower low-pass than upstream")
@pytest.mark.parametrize("rate", [8000, 16000, 44100])
def test_the_network_input_matches_upstream(rate):
    upstream = np.load(_UPSTREAM)
    model = APBWEAdapter()
    model._sess = _Recorder()
    model.upscale(upstream[f"x{rate}"], rate)

    feeds = model._sess.feeds
    spectrum = np.exp(feeds["log_amp"][0]) * np.exp(1j * feeds["pha"][0])
    np.testing.assert_allclose(spectrum[:, ::4], upstream[f"spectrum{rate}"], rtol=0, atol=1e-4)
