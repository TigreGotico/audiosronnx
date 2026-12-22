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


@pytest.mark.xfail(strict=True, reason="dpdfnet defect")
def test_identity_graph_returns_the_whole_clip(graphs):
    x = _tone(16000)
    out, _ = load_denoise("dpdfnet", model="dpdfnet2").denoise(x, 16000)
    np.testing.assert_allclose(out, x, atol=1e-3)


@pytest.mark.xfail(strict=True, reason="dpdfnet defect")
def test_clip_shorter_than_one_window_is_not_zeroed(graphs):
    x = _tone(16000, 0.01)
    out, _ = load_denoise("dpdfnet", model="dpdfnet2").denoise(x, 16000)
    np.testing.assert_allclose(out, x, atol=1e-3)


@pytest.mark.parametrize("in_rate,out_rate", [
    pytest.param(6000, 8000, marks=pytest.mark.xfail(strict=True)), pytest.param(8000, 8000, marks=pytest.mark.xfail(strict=True)), pytest.param(11025, 16000, marks=pytest.mark.xfail(strict=True)), pytest.param(16000, 16000, marks=pytest.mark.xfail(strict=True)),
    (22050, 48000), (44100, 48000), (48000, 48000), (96000, 48000),
])
def test_variant_follows_the_input_rate(graphs, in_rate, out_rate):
    out, rate = load_denoise().denoise(_tone(in_rate), in_rate)
    assert rate == out_rate
    assert out.size == out_rate


@pytest.mark.xfail(strict=True, reason="dpdfnet defect")
def test_empty_input_reports_the_rate_of_the_variant(graphs):
    out, rate = load_denoise().denoise(np.zeros(0, dtype=np.float32), 8000)
    assert (out.size, rate) == (0, 8000)
    assert graphs.loaded == []


@pytest.mark.xfail(strict=True, reason="dpdfnet defect")
def test_each_graph_loads_once_when_rates_alternate(graphs):
    dn = load_denoise()
    for in_rate in (8000, 16000, 8000, 16000, 8000):
        dn.denoise(_tone(in_rate, 0.1), in_rate)
        assert dn.sample_rate == in_rate
    assert graphs.loaded == ["dpdfnet2_8khz.onnx", "dpdfnet2.onnx"]


@pytest.mark.xfail(strict=True, reason="dpdfnet defect")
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


@pytest.mark.xfail(strict=True, reason="dpdfnet defect")
def test_denoise_file_writes_the_rate_of_the_variant(graphs, tmp_path):
    sf.write(tmp_path / "in.wav", _tone(8000), 8000)
    load_denoise().denoise_file(str(tmp_path / "in.wav"), str(tmp_path / "out.wav"))
    assert sf.info(str(tmp_path / "out.wav")).samplerate == 8000


@pytest.mark.xfail(strict=True, reason="dpdfnet defect")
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
