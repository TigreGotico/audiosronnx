"""Every STFT engine gives speech up to the last sample of the clip.

The graphs are replaced by identities, so each engine must give back its input.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from audiosronnx._kaiser import kaiser_resample
from audiosronnx._stft import istft
from audiosronnx.engines.apbwe import APBWEAdapter
from audiosronnx.engines.flowhigh import FLowHighAdapter
from audiosronnx.engines.gtcrn import GTCRNAdapter
from audiosronnx.engines.lavasr import LavaSRAdapter
from audiosronnx.engines.mossformer2 import MossFormer2Adapter
from audiosronnx.engines.mpsenet import MPSENetAdapter
from test.conftest import RESOURCES

#: torch.istft outputs for random spectra. Made with torch 2.x on CPU:
#: ``torch.istft(spec, n_fft, hop, n_fft, window, center=True, length=n)`` with the
#: window and ``n`` of each case, and ``spec`` from ``torch.randn`` (seed 0).
_TORCH = os.path.join(RESOURCES, "istft_torch.npz")
_XFAIL = pytest.mark.xfail(strict=True, reason="istft zero-fills the last samples")
_CASES = [pytest.param(c, marks=_XFAIL) for c in ("gtcrn", "mpsenet", "apbwe", "flowhigh")]
_CASES.append("cmgan_whole_hops")


@pytest.mark.parametrize("case", _CASES)
def test_istft_with_length_matches_torch(case):
    data = np.load(_TORCH)
    n_fft, hop = data[f"{case}_geometry"]
    want = data[f"{case}_wav"]
    got = istft(data[f"{case}_spec"], n_fft=int(n_fft), hop_size=int(hop),
                win_size=int(n_fft), length=want.size, window=data[f"{case}_window"])
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


def _tone(rate: int, n: int) -> np.ndarray:
    return (0.3 * np.sin(2 * np.pi * 440 * np.arange(n) / rate)).astype(np.float32)


class _Arg:
    def __init__(self, name, shape=None):
        self.name, self.shape = name, shape


class _Graph:
    def __init__(self, inputs, run):
        self.inputs, self._run = inputs, run

    def get_inputs(self):
        return self.inputs

    def get_outputs(self):
        return [_Arg("out")]

    def run(self, names, feeds):
        return self._run(feeds)


@pytest.mark.xfail(strict=True, reason="the end of the clip is lost")
# Each length leaves almost one whole hop after the last STFT frame.
@pytest.mark.parametrize("n", [100, 256 * 20 + 255])
def test_gtcrn_keeps_the_end(n):
    model = GTCRNAdapter()
    model._sess = _Graph([_Arg("mix")], lambda feeds: [feeds["mix"]])
    x = _tone(16000, n)
    out, _ = model.denoise(x, 16000)
    np.testing.assert_allclose(out, x, atol=1e-3)


@pytest.mark.xfail(strict=True, reason="the end of the clip is lost")
@pytest.mark.parametrize("n", [60, 100 * 50 + 99])
def test_mpsenet_keeps_the_end(n):
    model = MPSENetAdapter()
    model._sess = _Graph([], lambda feeds: [feeds["amp"], feeds["pha"]])
    x = _tone(16000, n)
    out, _ = model.denoise(x, 16000)
    np.testing.assert_allclose(out, x, atol=1e-3)


@pytest.mark.xfail(strict=True, reason="the end of the clip is lost")
def test_apbwe_keeps_the_end():
    model = APBWEAdapter()
    model._sess = _Graph([_Arg("amp"), _Arg("pha")], lambda f: [f["amp"], f["pha"]])
    x = _tone(48000, 80 * 200 + 76)  # the internal 12 kHz pass needs 4k
    out, _ = model.upscale(x, 48000)
    want = kaiser_resample(kaiser_resample(x, 48000, 12000), 12000, 48000)
    np.testing.assert_allclose(out, want, atol=1e-2)


@pytest.mark.xfail(strict=True, reason="the end of the clip is lost")
@pytest.mark.parametrize("n", [100, 480 * 40 + 479])
def test_flowhigh_keeps_the_end(n):
    """The vocoder gives 480 samples per mel frame; all of the clip must have a frame."""
    model = FLowHighAdapter(merge=False)
    model._flow = _Graph([], lambda f: [np.zeros_like(f["x"])])
    model._voc = _Graph([], lambda f: [np.ones((1, 480 * f["mel"].shape[2]), np.float32)])
    out, _ = model.upscale(_tone(48000, n), 48000)
    assert out.size == n
    assert np.all(out == 1.0)


@pytest.mark.xfail(strict=True, reason="the end of the clip is lost")
@pytest.mark.parametrize("n", [1000, 1920 + 384 * 30 + 383])
def test_mossformer2_keeps_the_end(n):
    model = MossFormer2Adapter()
    model._sess = _Graph(
        [_Arg("feats")],
        lambda f: [np.ones((1, f["feats"].shape[1], 961), dtype=np.float32)])
    x = _tone(48000, n)
    out, _ = model.denoise(x, 48000)
    np.testing.assert_allclose(out, x, atol=1e-3)


@pytest.mark.xfail(strict=True, reason="the chunk blend drops the first frame")
@pytest.mark.parametrize("n", [600, 16000])
def test_lavasr_denoiser_stage_keeps_the_start(n):
    """The blend of the denoiser chunks must not drop the first STFT frame."""
    model = LavaSRAdapter(denoise=True)
    model._denoiser = _Graph([_Arg("spec")], lambda f: [f["spec"]])
    x = _tone(16000, n)
    np.testing.assert_allclose(model._run_denoiser(x), x, atol=1e-3)
