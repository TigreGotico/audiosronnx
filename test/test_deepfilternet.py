"""DeepFilterNet denoise engine: registry wiring + the DSP that lives outside the graph.

No weights required — the pieces exercised here are the ones the graphs do not carry.
"""
from __future__ import annotations

import numpy as np
import pytest

from audiosronnx import ENGINE_REGISTRY, available_denoisers, available_models, get_engine, load_denoise
from audiosronnx._kaiser import kaiser_resample
from audiosronnx.engines.deepfilternet import DeepFilterNetAdapter


def test_registered_as_a_denoiser():
    assert "deepfilternet" in available_models()
    assert "deepfilternet" in available_denoisers()
    entry = get_engine("deepfilternet")
    assert entry.kind == "denoise"
    # a denoiser preserves the rate rather than upscaling to 48 kHz
    assert entry.input_sample_rate == entry.output_sample_rate == 48000


def test_load_denoise_rejects_an_sr_engine():
    with pytest.raises(ValueError, match="load_sr"):
        load_denoise("lavasr")


def test_sr_engines_are_not_denoisers():
    assert not {"lavasr", "novasr", "apbwe", "hifiganbwe"} & set(available_denoisers())


def test_pad_feat_applies_the_encoder_lookahead():
    """``pad_feat`` drops ``lookahead`` frames from the front and zero-fills the tail.

    The model does this before the encoder and it is not in the exported graph; skipping it
    puts every mask/coefficient out of step with the spectrum.
    """
    t = 6
    x = np.arange(t, dtype=np.float32).reshape(1, 1, t, 1)  # frames 0..5
    out = DeepFilterNetAdapter._pad_feat(x, lookahead=2)
    assert out.shape == x.shape                       # length preserved
    assert out[0, 0, :, 0].tolist() == [2, 3, 4, 5, 0, 0]


def test_pad_feat_is_a_noop_without_lookahead():
    x = np.arange(4, dtype=np.float32).reshape(1, 1, 4, 1)
    assert np.array_equal(DeepFilterNetAdapter._pad_feat(x, lookahead=0), x)


def test_deep_filter_is_freq_major_and_only_touches_low_bins():
    """``df_dec`` emits ``[B, T, F, O, 2]`` — freq-major. A delta-at-tap-2 filter with the
    lookahead must reproduce the current frame, and bins above ``nb_df`` stay untouched.
    """
    adapter = DeepFilterNetAdapter.__new__(DeepFilterNetAdapter)  # no weights needed
    frames, bins = 4, 481
    spec = (np.arange(frames * bins, dtype=np.float32).reshape(1, frames, bins)
            + 1j * np.zeros((1, frames, bins), np.float32))
    # identity filter: tap index == df_order-1-df_lookahead == 2 selects the current frame
    coefs = np.zeros((1, frames, 96, 5, 2), dtype=np.float32)
    coefs[:, :, :, 2, 0] = 1.0
    out = adapter._deep_filter(spec, coefs.reshape(1, frames, 96 * 5 * 2), frames)
    assert np.allclose(out[0, :, :96].real, spec[0, :, :96].real)   # low bins reproduced
    assert np.allclose(out[0, :, 96:], spec[0, :, 96:])             # high bins untouched


class _Graph:
    """Stands for one ONNX session: ``run`` returns what ``outputs`` makes of the feeds."""

    def __init__(self, outputs):
        self.run = lambda _names, feeds: outputs(feeds)


def _identity_coefs(feeds):
    frames = feeds["emb"].shape[2]
    coefs = np.zeros((1, frames, 96, 5, 2), dtype=np.float32)
    coefs[:, :, :, 2, 0] = 1.0  # the tap of the current frame
    return [coefs.reshape(1, frames, 960)]


@pytest.fixture
def pass_through():
    """The adapter with a model that changes nothing, around the real ``libdf`` STFT."""
    libdf = pytest.importorskip("libdf")
    adapter = DeepFilterNetAdapter.__new__(DeepFilterNetAdapter)  # no weights needed
    adapter._mask_only = False
    adapter._df = libdf.DF(sr=48000, fft_size=960, hop_size=480, nb_bands=32, min_nb_erb_freqs=2)
    adapter._erb_fb = adapter._df.erb_widths()
    adapter._enc = _Graph(lambda feeds: [feeds["feat_erb"]] * 7)
    adapter._erb_dec = _Graph(lambda feeds: [np.ones_like(feeds["emb"])])  # unit gains
    adapter._df_dec = _Graph(_identity_coefs)
    return adapter


def _noise(n: int) -> np.ndarray:
    return np.random.default_rng(0).uniform(-0.5, 0.5, n).astype(np.float32)


@pytest.mark.parametrize("n", [1, 100, 479, 481, 48000, 48123])
def test_the_output_is_aligned_with_the_input(pass_through, n):
    x = _noise(n)
    out, rate = pass_through.denoise(x, sample_rate=48000)
    assert rate == 48000 and out.shape == x.shape
    assert np.max(np.abs(out - x)) < 1e-5


def test_the_output_of_another_rate_is_aligned_with_the_resampled_input(pass_through):
    x = _noise(16007)
    out, rate = pass_through.denoise(x, sample_rate=16000)
    expected = kaiser_resample(x, 16000, 48000)
    assert rate == 48000 and out.shape == expected.shape
    assert np.max(np.abs(out - expected)) < 1e-5


class _Tap:
    """``libdf.DF`` that keeps the spectrum it is asked to synthesise."""

    def __init__(self, df):
        self.analysis, self._synthesis = df.analysis, df.synthesis

    def synthesis(self, spec):
        self.spec = np.array(spec)
        return self._synthesis(spec)


def test_the_deep_filter_reads_the_noisy_spectrum(pass_through):
    """Random gains and taps: with unit gains the masked and the noisy spectrum are equal.

    The expected spectrum follows ``forward`` of upstream ``df/deepfilternet3.py``, summed
    here over frame, bin and tap: the low 96 bins are the filter of the noisy spectrum at
    frames ``t-2 .. t+2``, and the bins above are the noisy spectrum times the band gain.
    """
    import libdf

    x = _noise(4800)
    stft = libdf.DF(sr=48000, fft_size=960, hop_size=480, nb_bands=32, min_nb_erb_freqs=2)
    noisy = stft.analysis(np.pad(x, (0, 960))[None])[0]
    frames, bins = noisy.shape
    rng = np.random.default_rng(1)
    gains = rng.uniform(0.0, 1.0, (1, 1, frames, 32)).astype(np.float32)
    taps = rng.uniform(-0.5, 0.5, (1, frames, 96, 5, 2)).astype(np.float32)

    expected = np.zeros((frames, bins), dtype=np.complex128)
    for t in range(frames):
        band_of_bin = [b for b, width in enumerate(stft.erb_widths()) for _ in range(width)]
        for f in range(bins):
            if f >= 96:
                expected[t, f] = noisy[t, f] * gains[0, 0, t, band_of_bin[f]]
                continue
            for tap in range(5):
                if 0 <= t - 2 + tap < frames:
                    weight = complex(taps[0, t, f, tap, 0], taps[0, t, f, tap, 1])
                    expected[t, f] += weight * noisy[t - 2 + tap, f]

    pass_through._df = _Tap(pass_through._df)
    pass_through._erb_dec = _Graph(lambda feeds: [gains])
    pass_through._df_dec = _Graph(lambda feeds: [taps.reshape(1, frames, 960)])
    pass_through.denoise(x, sample_rate=48000)
    got = pass_through._df.spec[0]
    assert np.allclose(got[:8], expected[:8], rtol=1e-5, atol=1e-7)  # frames clear of the end
    assert got.shape == expected.shape and np.allclose(got, expected, rtol=1e-5, atol=1e-7)


def test_mask_only_applies_the_band_gains_and_skips_the_deep_filter(pass_through):
    import libdf

    x = _noise(4800)
    stft = libdf.DF(sr=48000, fft_size=960, hop_size=480, nb_bands=32, min_nb_erb_freqs=2)
    noisy = stft.analysis(np.pad(x, (0, 960))[None])[0]
    frames = noisy.shape[0]
    gains = np.random.default_rng(1).uniform(0.0, 1.0, (1, 1, frames, 32)).astype(np.float32)
    band_gains = np.repeat(gains[0, 0], stft.erb_widths().astype(int), axis=1)

    def unused(feeds):
        raise AssertionError("mask_only must not run the deep-filter decoder")

    pass_through._mask_only = True
    pass_through._df = _Tap(pass_through._df)
    pass_through._erb_dec = _Graph(lambda feeds: [gains])
    pass_through._df_dec = _Graph(unused)
    pass_through.denoise(x, sample_rate=48000)
    assert np.allclose(pass_through._df.spec[0], noisy * band_gains, rtol=1e-5, atol=1e-7)
