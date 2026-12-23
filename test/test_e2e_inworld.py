"""The Inworld voice isolator: framing and windows without weights, then the real graph.

The expected audio of the parity tests is upstream's own: the golden fixtures of
``inworld-ai/voice-isolator``, rendered by the training code and not by the released
package, with upstream's tolerance of 1e-4.
"""
from __future__ import annotations

from urllib.error import HTTPError, URLError

import numpy as np
import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

import audiosronnx.resolver
from audiosronnx._windows import crossfade_windows
from audiosronnx.engines.inworld import _HOP, _N_FFT, _SR, _WINDOW, _OVERLAP, InworldAdapter

_FIXTURES = ("https://raw.githubusercontent.com/inworld-ai/voice-isolator/"
             "81e8779bb541a3028679caeaa9008ae086d0cc87/tests/fixtures/")


# --------------------------------------------------------------------------- #
# Framing and windows (no weights) — always runs.
# --------------------------------------------------------------------------- #
class _FakeSession:
    """Returns ``gain`` times the spectrum as the correction, and records each spectrum."""

    def __init__(self, gain):
        self.gain, self.specs = gain, []

    def run(self, _, feed):
        self.specs.append(feed["spectrum"])
        return [self.gain * feed["spectrum"]]


def _fake(gain):
    eng = InworldAdapter()
    eng._sess = _FakeSession(gain)
    return eng


def _noise(n):
    return (0.1 * np.random.RandomState(0).randn(n)).astype(np.float32)


def test_registry_entry():
    from audiosronnx import get_engine

    entry = get_engine("inworld")
    assert entry.license == "Apache-2.0"
    assert entry.kind == "denoise"
    assert entry.input_sample_rate == entry.output_sample_rate == 48000


def test_empty_input_needs_no_graph():
    out, rate = InworldAdapter().denoise(np.zeros(0, dtype=np.float32), _SR)
    assert out.size == 0 and rate == _SR


@pytest.mark.parametrize("n", [1, 479, 1024, 1025, 48000, 48479, _WINDOW, _WINDOW + 1, 11 * _SR])
def test_a_full_correction_cancels_every_sample(n):
    """correction = -spectrum must give silence up to the last sample, past the last hop."""
    out, _ = _fake(-1.0).denoise(_noise(n), _SR)
    assert out.size == n
    assert np.abs(out).max() < 1e-6


@pytest.mark.parametrize("n", [1, 48479, _WINDOW + 1, 11 * _SR])
def test_no_correction_returns_the_input(n):
    x = _noise(n)
    out, _ = _fake(0.0).denoise(x, _SR)
    np.testing.assert_allclose(out, x, atol=1e-7)


@pytest.mark.parametrize("n, mode", [(1024, "constant"), (1025, "reflect"), (5000, "reflect")])
def test_spectrum_layout(n, mode):
    """[1, bins, frames, real/imag] of centred frames under a periodic Hann window."""
    x = _noise(n)
    eng = _fake(0.0)
    eng.denoise(x, _SR)
    spec, = eng._sess.specs
    assert spec.shape == (1, _N_FFT // 2 + 1, 1 + n // _HOP, 2)
    assert spec.dtype == np.float32
    t = np.arange(_N_FFT)
    hann = np.sin(np.pi * t / _N_FFT) ** 2
    padded = np.pad(x.astype(np.float64), _N_FFT // 2, mode=mode)
    frame, k = 2, 37
    expected = (padded[frame * _HOP:frame * _HOP + _N_FFT] * hann
                * np.exp(-2j * np.pi * k * t / _N_FFT)).sum()
    np.testing.assert_allclose(spec[0, k, frame], [expected.real, expected.imag], atol=1e-5)


def test_one_window_up_to_eight_seconds():
    eng = _fake(0.0)
    eng.denoise(_noise(_WINDOW), _SR)
    assert len(eng._sess.specs) == 1
    eng.denoise(_noise(_WINDOW + 1), _SR)
    assert [s.shape[2] for s in eng._sess.specs] == [801, 801, 801]


def test_last_window_is_full_and_fades_in_where_the_previous_one_fades_out():
    (s0, w0), (s1, w1) = crossfade_windows(11 * _SR, _WINDOW, _OVERLAP)
    assert (s0, s1) == (0, 3 * _SR)
    assert w0[6 * _SR - 1] == 1.0 and w0[-1] == 0.0
    # half way through the 2 s crossfade
    assert w0[7 * _SR] == pytest.approx(0.5, abs=1e-4)
    assert w1[4 * _SR] == pytest.approx(0.5, abs=1e-4)
    # 6 s of the clip is 3 s into the last window: silent before, full from 8 s of the clip
    assert not w1[:3 * _SR + 1].any()
    assert (w1[5 * _SR - 1:] == 1.0).all()


def test_windows_advance_by_six_seconds():
    windows = crossfade_windows(21 * _SR, _WINDOW, _OVERLAP)
    assert [start / _SR for start, _ in windows] == [0, 6, 12, 13]


@pytest.mark.parametrize("n", [_WINDOW + 1, 11 * _SR, 14 * _SR, 14 * _SR + 1, 27 * _SR + 77])
def test_crossfades_sum_to_one(n):
    total = np.zeros(n)
    for start, weight in crossfade_windows(n, _WINDOW, _OVERLAP):
        assert weight.size == _WINDOW
        total[start:start + _WINDOW] += weight
    np.testing.assert_allclose(total, 1.0, atol=1e-6)


def test_non_finite_input_raises():
    x = _noise(4800)
    x[500] = np.nan
    with pytest.raises(ValueError, match="audio contains NaN/inf"):
        _fake(0.0).denoise(x, _SR)


def test_resamples_to_48k():
    out, rate = _fake(0.0).denoise(_noise(16000), 16000)
    assert rate == _SR and out.size == _SR


def test_resamples_with_the_upstream_preset():
    """A unit impulse at 16 kHz reaches the graph as torchaudio's kaiser_best kernel.

    The values are from torchaudio 2.11.1, for x[128] = 1 in 256 zeros:
    resample(x, 16000, 48000, resampling_method="sinc_interp_kaiser",
    lowpass_filter_width=64, rolloff=0.9475937167399596, beta=14.769656459379492).
    """
    at = [384, 385, 386, 388, 391, 415, 416, 448, 500, 570]
    expected = [0.9475937, 0.799419, 0.4368552, -0.1753056, 0.0832559,
                -0.0158459, 0.00828, 0.0045044, 0.0005763, 0.0000008]
    x = np.zeros(256, dtype=np.float32)
    x[128] = 1.0
    out, _ = _fake(0.0).denoise(x, 16000)          # no correction: the resampled input
    np.testing.assert_allclose(out[at], expected, atol=2e-6)


def test_session_runs_without_the_memory_arena(monkeypatch, tmp_path):
    """With the arena, a clip of two windows takes gigabytes more."""
    import onnxruntime as ort

    seen = {}
    monkeypatch.setattr(ort, "InferenceSession", lambda path, **kw: seen.update(kw))
    graph = tmp_path / "graph.onnx"
    graph.touch()
    InworldAdapter(onnx_path=str(graph))._ensure_models()
    assert seen["sess_options"].enable_cpu_mem_arena is False


def _golden(name):
    """The input path and the expected render of an upstream fixture; skips offline."""
    try:
        return [audiosronnx.resolver.resolve(f"{_FIXTURES}{name}/{f}")
                for f in ("input.wav", "expected.npy")]
    except HTTPError:                              # GitHub answered: the file is wrong
        raise
    except (URLError, ConnectionError, TimeoutError) as exc:
        pytest.skip(f"GitHub cannot be reached: {exc}")


@pytest.mark.parametrize("error, outcome", [
    (HTTPError("url", 404, "Not Found", {}, None), HTTPError),
    (URLError("offline"), pytest.skip.Exception),
    (ConnectionResetError("reset"), pytest.skip.Exception),
], ids=["not-found", "offline", "reset"])
def test_golden_loader_skips_only_on_a_network_error(monkeypatch, error, outcome):
    def resolve(ref):
        raise error

    monkeypatch.setattr(audiosronnx.resolver, "resolve", resolve)
    with pytest.raises(BaseException) as caught:
        _golden("offline_3s")
    assert caught.type is outcome


# --------------------------------------------------------------------------- #
# Inference (weights) — skipped if unavailable.
# --------------------------------------------------------------------------- #
def _isolator():
    from audiosronnx import load_denoise

    try:
        eng = load_denoise("inworld")
        eng._ensure_models()
        return eng
    except LocalEntryNotFoundError as exc:
        pytest.skip(f"inworld weights unavailable: {exc}")


@pytest.fixture(scope="module")
def isolator():
    eng = _isolator()
    yield eng
    eng._sess = None                       # the session holds gigabytes: free it here


@pytest.mark.parametrize("name", ["offline_3s", "offline_11s"])
def test_matches_the_upstream_golden_render(isolator, name):
    """3 s is a single pass; 11 s is two windows with a crossfade."""
    import soundfile as sf

    wav, npy = _golden(name)
    x, sr = sf.read(wav, dtype="float32")
    expected = np.load(npy, allow_pickle=False)
    out, rate = isolator.denoise(x, sr)
    assert rate == _SR and out.shape == expected.shape
    np.testing.assert_allclose(out, expected, atol=1e-4)


def test_removes_broadband_noise(isolator, speech16k_path):
    import soundfile as sf

    from audiosronnx._kaiser import kaiser_resample

    clean, sr = sf.read(speech16k_path, dtype="float32")
    noisy = (clean + 0.05 * np.random.RandomState(42).randn(clean.size)).astype(np.float32)
    out, _ = isolator.denoise(noisy, sr)
    ref = kaiser_resample(clean, sr, _SR)
    before = kaiser_resample(noisy, sr, _SR)

    def snr(x):
        return 10 * np.log10((ref ** 2).sum() / ((x - ref) ** 2).sum())

    assert snr(out) > snr(before) + 3.0


@pytest.mark.parametrize("x", [
    np.array([0.5], dtype=np.float32),
    np.zeros(_SR, dtype=np.float32),
    (np.random.RandomState(1).randn(_SR) * 1e4).astype(np.float32),
], ids=["one-sample", "silence", "very-loud"])
def test_degenerate_input_stays_finite(isolator, x):
    out, _ = isolator.denoise(x, _SR)
    assert out.size == x.size
    assert np.isfinite(out).all()
