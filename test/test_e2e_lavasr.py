"""End-to-end LavaSR inference. Skipped when the ONNX weights are unavailable."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def test_lavasr_upscales_16k_to_48k(load_engine, speech16k_path):
    model = load_engine("lavasr")
    out, sr = model.upscale(speech16k_path)
    assert sr == 48000
    assert out.dtype == np.float32
    assert out.size > 0
    # output must not be silent
    assert float(np.max(np.abs(out))) > 1e-3


def test_lavasr_accepts_8k_input(load_engine, speech8k_path):
    model = load_engine("lavasr")
    out, sr = model.upscale(speech8k_path)
    assert sr == 48000
    assert float(np.max(np.abs(out))) > 1e-3


def test_lavasr_array_input(load_engine, sine_16k):
    model = load_engine("lavasr")
    out, sr = model.upscale(sine_16k, 16000)
    assert sr == 48000
    # a 300 Hz tone upscaled should retain energy near ~1s * 48k samples
    assert out.size > 40000


def _snr(reference, out):
    return 10 * np.log10(np.sum(reference ** 2) / np.sum((reference - out) ** 2))


def test_lavasr_graphs_give_the_upstream_audio(load_engine):
    """The values come from upstream torch, see test/fixtures/make_lavasr_upstream.py."""
    model = load_engine("lavasr", denoise=True)
    model._ensure_models()
    with np.load(Path(__file__).parent / "fixtures" / "lavasr_upstream.npz") as upstream:
        denoised = model._run_denoiser(upstream["wave16"])[:upstream["denoised"].size]
        # The network reads the log of near-silent bins, where the rounding of the two
        # FFTs differs: upstream's own core gives 57 dB on our spectrum.
        assert _snr(upstream["denoised"], denoised) > 50
        assert _snr(upstream["audio"], model._run_enhancer(upstream["wave48"])) > 35
