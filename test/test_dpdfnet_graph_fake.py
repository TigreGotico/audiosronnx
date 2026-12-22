"""dpdfnet around a fake graph: variant selection and the length of the output.

The fake returns each spectrum frame four frames late, which is the delay of the
published graphs, so the engine must give back its input unchanged.
"""
from __future__ import annotations

import threading

import numpy as np
import onnxruntime
import pytest
import soundfile as sf

from audiosronnx import load_denoise
from audiosronnx._kaiser import kaiser_resample
from audiosronnx.engines import dpdfnet

_DELAY = 4  # frames

_BINS = {"dpdfnet2_8khz.onnx": 81, "dpdfnet2.onnx": 161, "dpdfnet2_48khz_hr.onnx": 481}


class _Arg:
    def __init__(self, name, shape):
        self.name, self.shape = name, shape


class _DelayGraph:
    def __init__(self, path, during_run):
        self.bins = _BINS[path]
        self.during_run = during_run

    def get_inputs(self):
        return [_Arg("spec", [1, 1, self.bins, 2]), _Arg("state", [1])]

    def get_outputs(self):
        return [_Arg("spec_e", [1]), _Arg("state_out", [1])]

    def get_modelmeta(self):
        meta = {"state_size": str(_DELAY * self.bins * 2),
                "erb_norm_state_size": "1", "erb_norm_init": "0",
                "spec_norm_state_size": "1", "spec_norm_init": "0"}
        return type("Meta", (), {"custom_metadata_map": meta})

    def run(self, outputs, feed):
        self.during_run(self.bins)
        held = np.concatenate([feed["state"].reshape(_DELAY, self.bins, 2), feed["spec"][0]])
        return [held[None, :1], held[1:].reshape(-1)]


@pytest.fixture
def graphs(monkeypatch):
    """Replace the weights and onnxruntime; record every graph that is loaded."""
    class Graphs:
        loaded: list = []
        during_run = staticmethod(lambda bins: None)

    def session(path, **_):
        Graphs.loaded.append(path)
        return _DelayGraph(path, lambda bins: Graphs.during_run(bins))

    monkeypatch.setattr(dpdfnet, "resolve", lambda name, **_: name)
    monkeypatch.setattr(onnxruntime, "InferenceSession", session)
    return Graphs


def _tone(rate: int, seconds: float = 1.0) -> np.ndarray:
    t = np.arange(int(rate * seconds)) / rate
    return (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def test_identity_graph_returns_the_whole_clip(graphs):
    x = _tone(16000)
    out, _ = load_denoise("dpdfnet", model="dpdfnet2").denoise(x, 16000)
    np.testing.assert_allclose(out, x, atol=1e-3)


def test_clip_shorter_than_one_window_is_not_zeroed(graphs):
    x = _tone(16000, 0.01)
    out, _ = load_denoise("dpdfnet", model="dpdfnet2").denoise(x, 16000)
    np.testing.assert_allclose(out, x, atol=1e-3)


@pytest.mark.parametrize("in_rate,out_rate", [
    (6000, 8000), (8000, 8000), (11025, 16000), (16000, 16000),
    (22050, 48000), (44100, 48000), (48000, 48000), (96000, 48000),
])
def test_variant_follows_the_input_rate(graphs, in_rate, out_rate):
    out, rate = load_denoise().denoise(_tone(in_rate), in_rate)
    assert rate == out_rate
    assert out.size == out_rate


def _band(top_hz: float, rate: int, level_above_db: float = -np.inf) -> np.ndarray:
    """One second of white noise up to ``top_hz``, with noise at another level above it."""
    x = np.random.default_rng(0).standard_normal(rate)
    spec = np.fft.rfft(x)
    spec[np.fft.rfftfreq(len(x), 1 / rate) > top_hz] *= 10 ** (level_above_db / 20)
    return (0.1 * np.fft.irfft(spec, n=len(x))).astype(np.float32)


def _click() -> np.ndarray:
    x = np.zeros(48000, dtype=np.float32)
    x[24000] = 0.9
    return x


@pytest.mark.parametrize("in_rate,top_hz", [(48000, 4000), (48000, 7000), (44100, 4000), (96000, 7000)])
def test_clip_without_a_high_band_uses_the_16k_graph(graphs, in_rate, top_hz):
    x = _band(top_hz, in_rate)
    out, rate = load_denoise().denoise(x, in_rate)
    assert graphs.loaded == ["dpdfnet2.onnx"]
    assert (out.size, rate) == (48000, 48000)
    ref = kaiser_resample(x, in_rate, 48000)
    assert np.corrcoef(out, ref)[0, 1] > 0.99


@pytest.mark.parametrize("x", [
    _band(24000, 48000),
    _band(12000, 48000),
    _band(4000, 48000, level_above_db=-60),
    np.zeros(48000, dtype=np.float32),
    _click(),
    np.full(1, 0.5, dtype=np.float32),
], ids=["full band", "12 kHz", "weak high band", "silence", "click", "1 sample"])
def test_other_clips_use_the_48k_graph(graphs, x):
    out, rate = load_denoise().denoise(x, 48000)
    assert graphs.loaded == ["dpdfnet2_48khz_hr.onnx"]
    assert (out.size, rate) == (x.size, 48000)


@pytest.mark.parametrize("x,graph", [
    (_band(9200, 48000), "dpdfnet2.onnx"),
    (_band(9700, 48000), "dpdfnet2_48khz_hr.onnx"),
    (_band(4000, 48000, level_above_db=-69), "dpdfnet2.onnx"),
    (_band(4000, 48000, level_above_db=-64), "dpdfnet2_48khz_hr.onnx"),
], ids=["9.2 kHz", "9.7 kHz", "-69 dB", "-64 dB"])
def test_limits_of_the_choice(graphs, x, graph):
    load_denoise().denoise(x, 48000)
    assert graphs.loaded == [graph]


@pytest.mark.xfail(strict=True, reason="rumble sets the spectral peak")
def test_loud_rumble_does_not_hide_the_high_band(graphs):
    x = _band(4000, 48000, level_above_db=-50)
    rumble = _band(120, 48000)
    x += 10 * x.std() / rumble.std() * rumble
    load_denoise().denoise(x, 48000)
    assert graphs.loaded == ["dpdfnet2_48khz_hr.onnx"]


@pytest.mark.parametrize("in_rate,size", [(48000, 24001), (48000, 24002), (44100, 22051), (22050, 9999)])
def test_length_does_not_depend_on_the_graph(graphs, in_rate, size):
    narrow, wide = _band(4000, in_rate)[:size], _band(in_rate / 2, in_rate)[:size]
    dn = load_denoise()
    assert dn.denoise(narrow, in_rate)[0].size == dn.denoise(wide, in_rate)[0].size


def test_named_model_ignores_the_bandwidth(graphs):
    load_denoise("dpdfnet", model="dpdfnet2_48khz").denoise(_band(4000, 48000), 48000)
    assert graphs.loaded == ["dpdfnet2_48khz_hr.onnx"]


def test_sample_rate_is_the_output_rate_of_the_last_call(graphs):
    dn = load_denoise()
    dn.denoise(_tone(8000), 8000)
    dn.denoise(_band(4000, 48000), 48000)
    assert graphs.loaded == ["dpdfnet2_8khz.onnx", "dpdfnet2.onnx"]
    assert dn.sample_rate == 48000


def test_empty_input_reports_the_rate_of_the_variant(graphs):
    out, rate = load_denoise().denoise(np.zeros(0, dtype=np.float32), 8000)
    assert (out.size, rate) == (0, 8000)
    assert graphs.loaded == []


def test_each_graph_loads_once_when_rates_alternate(graphs):
    dn = load_denoise()
    for in_rate in (8000, 16000, 8000, 16000, 8000):
        dn.denoise(_tone(in_rate, 0.1), in_rate)
        assert dn.sample_rate == in_rate
    assert graphs.loaded == ["dpdfnet2_8khz.onnx", "dpdfnet2.onnx"]


def test_call_at_another_rate_does_not_change_a_running_call(graphs):
    dn = load_denoise()
    other = []

    def run_16k_in_the_middle(bins):
        if bins == 81 and not other:
            other.append(None)
            thread = threading.Thread(
                target=lambda: other.append(dn.denoise(_tone(16000), 16000)))
            thread.start()
            thread.join()

    graphs.during_run = run_16k_in_the_middle
    x = _tone(8000)
    out, rate = dn.denoise(x, 8000)
    assert rate == 8000
    np.testing.assert_allclose(out, x, atol=1e-3)
    assert other[1][1] == 16000
    np.testing.assert_allclose(other[1][0], _tone(16000), atol=1e-3)


def test_denoise_file_writes_the_rate_of_the_variant(graphs, tmp_path):
    sf.write(tmp_path / "in.wav", _tone(8000), 8000)
    load_denoise().denoise_file(str(tmp_path / "in.wav"), str(tmp_path / "out.wav"))
    assert sf.info(str(tmp_path / "out.wav")).samplerate == 8000


def test_cli_reports_the_rate_it_wrote(graphs, tmp_path, capsys):
    from audiosronnx.cli import main

    sf.write(tmp_path / "in.wav", _tone(8000), 8000)
    main(["denoise", str(tmp_path / "in.wav"), str(tmp_path / "out.wav")])
    assert "(8000 Hz)" in capsys.readouterr().out


def test_board_scores_the_48k_checkpoint(graphs):
    """The published denoise board feeds 16 kHz audio to ``dpdfnet2_48khz``."""
    from benchmarks import harness

    engine = harness._load_engine("dpdfnet", "denoise", None, None)
    _, rate = engine.denoise(_tone(16000, 0.1), 16000)
    assert rate == 48000
    assert graphs.loaded == ["dpdfnet2_48khz_hr.onnx"]


def test_list_does_not_give_dpdfnet_one_rate(capsys):
    from audiosronnx.cli import main

    main(["list"])
    line = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("dpdfnet "))
    assert line.endswith("(any rate -> 8, 16 or 48 kHz, from the input)")
