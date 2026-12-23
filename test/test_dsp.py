"""Pure-numpy DSP helpers: kaiser resampling and torch-faithful STFT/ISTFT."""
from __future__ import annotations

import numpy as np
import pytest

from audiosronnx import _kaiser
from audiosronnx._kaiser import kaiser_resample
from audiosronnx._stft import istft, stft

RATES = (8000, 16000, 22050, 24000, 44100, 48000)


def test_kaiser_resample_length():
    x = np.random.randn(8000).astype(np.float32)
    y = kaiser_resample(x, 8000, 48000)
    assert abs(len(y) - 48000) <= 8
    assert y.dtype == np.float32


def test_kaiser_resample_noop():
    x = np.ones(100, dtype=np.float32)
    assert np.array_equal(kaiser_resample(x, 16000, 16000), x)


def test_kaiser_resample_preserves_tone():
    # a 1 kHz tone at 16 kHz, upsampled to 48 kHz, should stay a ~1 kHz tone
    t = np.arange(16000) / 16000.0
    x = np.sin(2 * np.pi * 1000 * t).astype(np.float32)
    y = kaiser_resample(x, 16000, 48000)
    spec = np.abs(np.fft.rfft(y))
    freqs = np.fft.rfftfreq(len(y), 1 / 48000)
    assert abs(freqs[int(np.argmax(spec))] - 1000) < 30


def test_stft_shape():
    x = np.random.randn(8000).astype(np.float32)
    spec = stft(x, 1024, 80, 320)
    assert spec.shape[0] == 1024 // 2 + 1


def test_stft_istft_roundtrip():
    x = (0.2 * np.sin(np.linspace(0, 200, 8000))).astype(np.float32)
    spec = stft(x, 1024, 80, 320)
    y = istft(spec, 1024, 80, 320, length=len(x))
    # ignore edges affected by centre padding
    a, b = 600, len(x) - 600
    assert np.max(np.abs(y[a:b] - x[a:b])) < 1e-3


def _reference_stft(x, n_fft, hop):
    """Unscaled torch.stft convention: zero-padded centre frames, periodic Hann."""
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)
    xp = np.pad(x.astype(np.float64), (n_fft // 2, n_fft // 2))
    n_frames = 1 + (len(xp) - n_fft) // hop
    frames = np.stack([xp[i * hop:i * hop + n_fft] * win for i in range(n_frames)])
    return np.fft.rfft(frames, axis=1).T


def test_lavasr_stft_matches_unscaled_reference():
    from audiosronnx.engines.lavasr import _stft

    t = np.arange(8000)
    x = (0.5 * np.sin(2 * np.pi * 440 * t / 16000)).astype(np.float32)
    ref = _reference_stft(x, 512, 256)
    spec = _stft(x, 16000, 512, 256)
    n = min(ref.shape[1], spec.shape[1])
    assert np.max(np.abs(spec[:, :n] - ref[:, :n])) < 1e-4
    # a 440 Hz tone of amplitude 0.5 peaks at amp * sum(window) / 2
    assert abs(np.abs(spec).max() - 0.5 * 256 / 2) < 1.0


def test_lavasr_istft_inverts_stft():
    from audiosronnx.engines.lavasr import _istft, _stft

    t = np.arange(8000)
    x = (0.5 * np.sin(2 * np.pi * 440 * t / 16000)).astype(np.float32)
    y = _istft(_stft(x, 16000, 512, 256), 16000, 512, 256, len(x))
    assert np.max(np.abs(y[512:-512] - x[512:-512])) < 1e-4


def _band_limited_noise(sr, seconds, top_hz):
    """White noise with every FFT bin above ``top_hz`` set to zero."""
    x = np.random.default_rng(0).standard_normal(int(sr * seconds))
    spec = np.fft.rfft(x)
    spec[np.fft.rfftfreq(len(x), 1 / sr) > top_hz] = 0
    return (0.1 * np.fft.irfft(spec, n=len(x))).astype(np.float32)


def _merged_probe_level(x, sr, probe_hz, **kwargs):
    """Amplitude of the enhancer's ``probe_hz`` tone in the output of a stub-model run."""
    from audiosronnx.engines.lavasr import LavaSRAdapter

    model = LavaSRAdapter(**kwargs)
    model._backbone = object()  # no weights: the enhancer is a 0.1 tone
    model._run_enhancer = lambda w: (
        0.1 * np.sin(2 * np.pi * probe_hz * np.arange(len(w)) / 48000)
    ).astype(np.float32)
    out, rate = model.upscale(x, sr)
    k = int(round(probe_hz * len(out) / rate))
    return 2 * np.abs(np.fft.rfft(out))[k] / len(out)


@pytest.mark.parametrize("sr,top_hz,probe_hz", [(16000, 4000, 6000), (48000, 7500, 7900)])
def test_lavasr_keeps_enhanced_band_above_input_bandwidth(sr, top_hz, probe_hz):
    x = _band_limited_noise(sr, 3, top_hz)
    assert abs(_merged_probe_level(x, sr, probe_hz) - 0.1) < 0.01


def test_lavasr_cutoff_hz_overrides_measured_bandwidth():
    x = _band_limited_noise(16000, 3, 4000)
    assert _merged_probe_level(x, 16000, 6000, cutoff_hz=8000) < 0.01


@pytest.mark.parametrize("seconds,gain,click", [
    (3, 1.0, False), (3, 0.001, False), (0.1, 1.0, False), (3, 1.0, True),
])
def test_measured_bandwidth_follows_bandwidth(seconds, gain, click):
    from audiosronnx._bandwidth import measured_bandwidth

    x = gain * _band_limited_noise(16000, seconds, 4000)
    if click:
        x[len(x) // 2] = 0.99
    assert 3900 <= measured_bandwidth(x, 16000) <= 4300


@pytest.mark.parametrize("x", [
    _band_limited_noise(16000, 1, 8000),
    np.zeros(16000, dtype=np.float32),
    np.zeros(1, dtype=np.float32),
])
def test_measured_bandwidth_of_full_band_or_silence_is_nyquist(x):
    from audiosronnx._bandwidth import measured_bandwidth

    assert measured_bandwidth(x, 16000) == 8000


@pytest.mark.parametrize("seconds,speech_seconds", [(40, 1.6), (120, 1.8)])
def test_measured_bandwidth_follows_short_speech_over_hum(seconds, speech_seconds):
    from audiosronnx._bandwidth import measured_bandwidth

    x = 0.001 * np.sin(2 * np.pi * 50 * np.arange(seconds * 16000) / 16000)
    speech = _band_limited_noise(16000, speech_seconds, 4000)
    x[16000:16000 + len(speech)] += speech
    assert 3900 <= measured_bandwidth(x.astype(np.float32), 16000) <= 4300


def test_lavasr_keeps_the_input_band_under_loud_rumble():
    """The enhancer must not replace real 3-8 kHz speech when rumble is 20 dB louder."""
    x = _band_limited_noise(16000, 3, 3000) + 0.01 * _band_limited_noise(16000, 3, 8000)
    rumble = _band_limited_noise(16000, 3, 120)
    x += 10 * x.std() / rumble.std() * rumble
    assert _merged_probe_level(x, 16000, 5000) < 0.01


@pytest.mark.parametrize("seconds", [0.001, 0.05, 3])
def test_measured_bandwidth_of_hum_alone_is_not_zero(seconds):
    from audiosronnx._bandwidth import measured_bandwidth

    hum = 0.1 * np.sin(2 * np.pi * 50 * np.arange(int(seconds * 16000)) / 16000)
    assert 200 <= measured_bandwidth(hum.astype(np.float32), 16000) <= 8000


def _single_pass_bandwidth(x, rate):
    """The definition of the estimate, over one spectrogram of the whole clip."""
    from scipy import signal

    frame = min(len(x), int(0.032 * rate))
    freqs, _, power = signal.spectrogram(x, rate, window="hann", nperseg=frame, noverlap=frame // 2)
    k = min(8, max(1, power.shape[1] // 20))
    level = np.sort(power, axis=1)[:, -k] * (freqs >= 200)
    return freqs[level > level.max() * 1e-6][-1]


@pytest.mark.parametrize("rate", [16000, 44100])
@pytest.mark.parametrize("blocks", [1, 2])
@pytest.mark.parametrize("extra", [-1, 0, 1, "one frame"])
def test_measured_bandwidth_in_blocks_equals_a_single_pass(rate, blocks, extra):
    """A wide-band burst across a block border fills 8 frames, so one lost frame shows."""
    from audiosronnx._bandwidth import _BLOCK_FRAMES, measured_bandwidth

    frame = int(0.032 * rate)
    hop = frame - frame // 2
    border = blocks * _BLOCK_FRAMES * hop
    x = _band_limited_noise(rate, (border + 20 * hop) / rate, 2000)
    burst = slice(border - 3 * hop, border + 4 * hop)
    wide = _band_limited_noise(rate, 7 * hop / rate, 6000)
    x[burst] = np.resize(wide, 7 * hop)
    for clip in (x, x[:border + frame // 2 + (hop if extra == "one frame" else extra)]):
        assert measured_bandwidth(clip, rate) == _single_pass_bandwidth(clip, rate)


def test_measured_bandwidth_counts_a_voice_peak_above_200_hz():
    """A 250 Hz peak hides a band 80 dB below it, although that is 40 dB below the rest."""
    from audiosronnx._bandwidth import measured_bandwidth

    x = _band_limited_noise(16000, 3, 3000) + 0.01 * _band_limited_noise(16000, 3, 8000)
    # spectral levels: the Hann window has a noise bandwidth of 1.5 bins of 31.25 Hz
    density = x.std() ** 2 / 3000
    tone = np.sqrt(2 * density * 1.5 * 31.25 * 1e4)
    x = 0.001 * (x + tone * np.sin(2 * np.pi * 250 * np.arange(len(x)) / 16000))
    assert 2900 <= measured_bandwidth(x.astype(np.float32), 16000) <= 3300


def test_measured_bandwidth_of_a_long_clip_uses_every_part():
    """The 0.3 s of full-band sound at the end of 60 s sets the edge."""
    from audiosronnx._bandwidth import measured_bandwidth

    x = _band_limited_noise(16000, 60, 2000)
    x[-4800:] = _band_limited_noise(16000, 0.3, 6000)
    assert 5900 <= measured_bandwidth(x, 16000) <= 6300


def test_lavasr_enhancer_is_fed_48khz_audio():
    # Upstream resamples to 48 kHz and keeps the 44.1 kHz mel filterbank of the
    # checkpoint config. A 4 kHz tone is then at 4000 * 44100 / 48000 = 3675 Hz on
    # that filterbank: band 60 of 80 (Slaney mel, 0-8 kHz). At 44.1 kHz it is 62.
    from types import SimpleNamespace

    from audiosronnx.engines.lavasr import LavaSRAdapter

    mels = []

    def backbone(_, feeds):
        mels.append(feeds["mel"])
        return [feeds["mel"]]

    def head(_, feeds):
        silent = np.zeros((1, 1025, feeds["hidden"].shape[2]), np.float32)
        return [silent, silent]

    model = LavaSRAdapter()
    model._backbone = SimpleNamespace(run=backbone, get_inputs=lambda: [SimpleNamespace(name="mel")])
    model._head = SimpleNamespace(run=head, get_inputs=lambda: [SimpleNamespace(name="hidden")])
    model.upscale((0.5 * np.sin(2 * np.pi * 4000 * np.arange(16000) / 16000)).astype(np.float32), 16000)

    mel = mels[0][0]
    assert 93 <= mel.shape[1] <= 95  # one second at 48 kHz, hop 512
    assert int(np.argmax(mel[:, mel.shape[1] // 2])) == 60


@pytest.mark.parametrize("denoise", [False, True])
@pytest.mark.parametrize("size", [1, 2, 100, 400, 512])
def test_lavasr_very_short_clip_has_the_right_length(size, denoise):
    from types import SimpleNamespace

    from audiosronnx.engines.lavasr import LavaSRAdapter

    def session(name, run):
        return SimpleNamespace(run=run, get_inputs=lambda: [SimpleNamespace(name=name)])

    def head(_, feeds):
        silent = np.zeros((1, 1025, feeds["x"].shape[2]), np.float32)
        return [silent, silent]

    model = LavaSRAdapter(denoise=denoise)
    model._backbone = session("x", lambda _, feeds: [feeds["x"]])
    model._head = session("x", head)
    model._denoiser = session("x", lambda _, feeds: [feeds["x"]])
    out, rate = model.upscale(np.full(size, 0.1, dtype=np.float32), 16000)
    assert (out.size, rate) == (3 * size, 48000)
    assert np.isfinite(out).all()


def test_lavasr_stft_of_a_short_clip_is_that_of_the_zero_padded_clip():
    from audiosronnx.engines.lavasr import _stft

    x = np.random.default_rng(0).standard_normal(300).astype(np.float32)
    padded = np.pad(x, (0, 212))
    np.testing.assert_array_equal(_stft(x, 16000, 512, 256), _stft(padded, 16000, 512, 256))


def _direct_sum(x: np.ndarray, orig_sr: int, new_sr: int) -> np.ndarray:
    """torchaudio's Kaiser resampler as one float64 sum over the input for each output sample."""
    lpw, beta = 16, 14.769656459379492
    base = min(orig_sr, new_sr) * 0.945  # cutoff in Hz
    n_out = -(-len(x) * new_sr // orig_sr)
    out = np.empty(n_out)
    for n in range(n_out):
        t = (np.arange(len(x)) / orig_sr - n / new_sr) * base
        near = np.abs(t) < lpw
        window = np.i0(beta * np.sqrt(1 - (t[near] / lpw) ** 2)) / np.i0(beta)
        out[n] = np.sum(x[near] * np.sinc(t[near]) * window) * base / orig_sr
    return out


@pytest.mark.parametrize("orig_sr", [1601, 8001, 44056])
def test_kaiser_resample_of_coprime_rates_matches_a_float64_sum(orig_sr):
    new_sr = 3200 if orig_sr == 1601 else 16000  # each grid needs several kernel blocks
    x = np.random.default_rng(0).uniform(-1, 1, 400).astype(np.float32)
    y = kaiser_resample(x, orig_sr, new_sr)
    assert np.max(np.abs(y - _direct_sum(x, orig_sr, new_sr))) < 1e-6


def test_each_pair_of_common_rates_is_one_kernel_block(monkeypatch):
    x = np.random.default_rng(0).uniform(-1, 1, 4800).astype(np.float32)
    inworld = {"lowpass_filter_width": 64, "rolloff": 0.9475937167399596}
    cases = [(a, b, kw) for a in RATES for b in RATES for kw in ({}, inworld)]
    default = [kaiser_resample(x, a, b, **kw) for a, b, kw in cases]
    monkeypatch.setattr(_kaiser, "_BLOCK", 1 << 30)
    for (a, b, kw), y in zip(cases, default):
        assert np.array_equal(kaiser_resample(x, a, b, **kw), y), (a, b, kw)

