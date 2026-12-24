"""End-to-end LavaSR inference. Skipped when the ONNX weights are unavailable."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from audiosronnx.engines.lavasr import _DEN_HOP, _DEN_NFFT, _DEN_PAD, _istft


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
    with np.load(Path(__file__).parent / "fixtures" / "lavasr_upstream.npz") as data:
        upstream = dict(data)
    wanted = upstream["denoised"]

    # the graph on upstream's own spectrum: no rounding of our transform
    spec = upstream["denoiser_spec"]
    ri = np.stack([spec.real, spec.imag]).transpose(0, 2, 1)[None]
    out = model._denoiser.run(None, {model._denoiser.get_inputs()[0].name: ri})[0]
    audio = _istft((out[0, 0] + 1j * out[0, 1]).T, _DEN_NFFT, _DEN_HOP, _DEN_PAD, wanted.size)
    assert _snr(wanted, audio) > 90

    # The network reads the log of near-silent bins, where the rounding of the two FFTs
    # differs, so the limit is low here. Chunks or zero padding stay below 22 dB.
    assert _snr(wanted, model._run_denoiser(upstream["wave16"])[:wanted.size]) > 40
    assert _snr(upstream["audio"], model._run_enhancer(upstream["wave48"])) > 35
