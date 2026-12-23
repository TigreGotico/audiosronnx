"""The lavasr framing against values from upstream's own torch code, with no weights.

``test/fixtures/make_lavasr_upstream.py`` makes the values.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from audiosronnx.engines.lavasr import LavaSRAdapter


@pytest.fixture(scope="module")
def upstream():
    with np.load(Path(__file__).parent / "fixtures" / "lavasr_upstream.npz") as data:
        return dict(data)


def _session(run):
    return SimpleNamespace(run=run, get_inputs=lambda: [SimpleNamespace(name="x")])


def test_the_enhancer_frames_and_overlaps_as_upstream(upstream):
    mels = []

    def head(_, feeds):
        return [upstream["spec"].real[None], upstream["spec"].imag[None]]

    model = LavaSRAdapter()
    model._backbone = _session(lambda _, feeds: mels.append(feeds["x"]) or [feeds["x"]])
    model._head = _session(head)
    out = model._run_enhancer(upstream["wave48"])

    np.testing.assert_allclose(mels[0][0], upstream["mel"], atol=2e-3)
    np.testing.assert_allclose(out, upstream["audio"], atol=1e-5)


def test_the_denoiser_frames_as_upstream(upstream):
    chunks = []
    model = LavaSRAdapter(denoise=True)
    model._denoiser = _session(lambda _, feeds: chunks.append(feeds["x"].copy()) or [feeds["x"]])
    model._run_denoiser(upstream["wave16"])

    # chunks of 63 frames start every 31: [1, (real, imag), T, F]
    seen = np.concatenate([chunks[0], chunks[1][:, :, 32:34]], axis=2)
    spec = (seen[0, 0] + 1j * seen[0, 1]).T
    np.testing.assert_allclose(spec, upstream["denoiser_spec"], atol=1e-3)


@pytest.mark.parametrize("size", [16384, 16284])
def test_the_denoiser_inverts_its_frames_to_the_end_of_the_clip(upstream, size):
    model = LavaSRAdapter(denoise=True)
    model._denoiser = _session(lambda _, feeds: [feeds["x"]])
    x = upstream["wave16"][:size]
    out = model._run_denoiser(x)

    assert out.shape == x.shape
    # The first 512 samples stay out: the chunk window is zero at frame 0.
    np.testing.assert_allclose(out[512:], x[512:], atol=1e-6)
