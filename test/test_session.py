"""Every engine loads its sessions once and passes its thread count, without a model."""
import copy
import json
import pickle
import sys
import threading
import time
import types
from collections import Counter

import huggingface_hub
import numpy as np
import onnxruntime
import pytest

from audiosronnx import (
    ENGINE_REGISTRY,
    EngineEntry,
    SRModel,
    cli,
    load_denoise,
    load_separate,
    load_sr,
)

_META = {"state_size": "4", "erb_norm_state_size": "2", "spec_norm_state_size": "2",
         "erb_norm_init": "0,0", "spec_norm_init": "0,0"}
_ENGINES = sorted(ENGINE_REGISTRY)
_LAZY = [n for n in _ENGINES if n != "deepfilternet"]  # it loads in the constructor
_LOADERS = {"sr": load_sr, "denoise": load_denoise, "enhance": load_denoise,
            "separate": load_separate}


@pytest.fixture
def sessions(monkeypatch, tmp_path):
    """Replace the model download, ONNX Runtime and libdf; list every session made."""
    made = []

    def download(filename, **_):
        path = tmp_path / filename.replace("/", "_")
        if filename.endswith(".npy"):
            np.save(path, np.zeros(1))
        else:
            path.write_text(json.dumps({"step_file": "step.onnx", "enroll_file": "enroll.onnx"}))
        return str(path)

    class Session:
        def __init__(self, path, sess_options=None, providers=None):
            time.sleep(0.05)  # long enough for a second thread to pass an unlocked check
            made.append((path, sess_options, providers))

        def get_modelmeta(self):
            return types.SimpleNamespace(custom_metadata_map=_META)

    libdf = types.ModuleType("libdf")
    libdf.DF = lambda **_: types.SimpleNamespace(erb_widths=lambda: None)
    monkeypatch.setitem(sys.modules, "libdf", libdf)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(onnxruntime, "InferenceSession", Session)
    return made


def _engine(name, **kwargs):
    return _LOADERS[ENGINE_REGISTRY[name].kind](name, **kwargs)


def _load(name, **kwargs):
    engine = _engine(name, **kwargs)
    if name != "deepfilternet":  # it makes its sessions in the constructor
        engine._ensure_models()


@pytest.mark.parametrize("name", _LAZY)
def test_two_threads_make_each_session_once(sessions, name):
    engine = _engine(name)
    start = threading.Barrier(2)

    def first_use():
        start.wait()
        engine._ensure_models()

    threads = [threading.Thread(target=first_use) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    counts = Counter(path for path, _, _ in sessions)
    assert counts and set(counts.values()) == {1}


@pytest.mark.parametrize("name", _LAZY)
def test_a_failed_load_is_made_again_in_full(sessions, monkeypatch, name):
    _load(name)
    graphs = sorted(path for path, _, _ in sessions)
    sessions.clear()
    engine = _engine(name)
    works = onnxruntime.InferenceSession

    def last_graph_fails(path, **kwargs):
        if len(sessions) == len(graphs) - 1:
            raise RuntimeError("broken graph")
        return works(path, **kwargs)

    monkeypatch.setattr(onnxruntime, "InferenceSession", last_graph_fails)
    with pytest.raises(RuntimeError):
        engine._ensure_models()
    monkeypatch.setattr(onnxruntime, "InferenceSession", works)
    sessions.clear()
    engine._ensure_models()
    assert sorted(path for path, _, _ in sessions) == graphs


@pytest.mark.xfail(strict=True, reason="the lock cannot be pickled")
@pytest.mark.parametrize("name", _LAZY)
def test_engine_can_be_copied_before_the_first_use(sessions, name):
    engine = _engine(name, num_threads=3)
    for clone in (pickle.loads(pickle.dumps(engine)), copy.deepcopy(engine)):
        clone._ensure_models()
    assert {options.intra_op_num_threads for _, options, _ in sessions} == {3}


@pytest.mark.parametrize("name", _ENGINES)
def test_num_threads_reaches_every_session(sessions, name):
    _load(name, num_threads=3)
    assert sessions
    assert {options.intra_op_num_threads for _, options, _ in sessions} == {3}
    assert {tuple(providers) for _, _, providers in sessions} == {("CPUExecutionProvider",)}


@pytest.mark.parametrize("name", _ENGINES)
def test_default_thread_count(sessions, monkeypatch, name):
    monkeypatch.setattr("os.cpu_count", lambda: 7)
    _load(name)
    # deepfilternet leaves the count to ONNX Runtime (0); the small voiceisolator step takes 1
    expected = {"deepfilternet": 0, "voiceisolator": 1}.get(name, 7)
    threads = {getattr(options, "intra_op_num_threads", 0) for _, options, _ in sessions}
    assert threads == {expected}


@pytest.mark.parametrize("name", _ENGINES)
@pytest.mark.parametrize("bad", [0, -1])
def test_thread_count_under_one_is_refused(sessions, name, bad):
    with pytest.raises(ValueError, match="num_threads"):
        _load(name, num_threads=bad)
    assert not sessions


@pytest.mark.parametrize("command, loader, engine", [
    ("upscale", "load_sr", "lavasr"),
    ("upscale-dir", "load_sr", "novasr"),
    ("denoise", "load_denoise", "gtcrn"),
    ("denoise-dir", "load_denoise", "dpdfnet"),
])
def test_cli_threads_flag(monkeypatch, command, loader, engine):
    class Loaded(Exception):
        pass

    def load(name, **kwargs):
        raise Loaded(kwargs)

    monkeypatch.setattr(cli, loader, load)
    with pytest.raises(Loaded) as loaded:
        cli.main([command, "in", "out", "--engine", engine, "--threads", "2"])
    assert loaded.value.args[0]["num_threads"] == 2


def test_cli_refuses_zero_threads(sessions, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["denoise", "in", "out", "--engine", "gtcrn", "--threads", "0"])
    assert exit_info.value.code == 2
    assert "num_threads must be 1 or more" in capsys.readouterr().err


class _NoOption(SRModel):
    """A third-party engine that does not know ``num_threads``."""

    def __init__(self, *, providers=None, cache_dir=None, revision=None):
        pass

    def _upscale_array(self, audio, sample_rate):
        return audio


class _NoOptionWithKwargs(_NoOption):
    def __init__(self, **cfg):
        SRModel.__init__(self, **cfg)


@pytest.fixture(params=[_NoOption, _NoOptionWithKwargs])
def custom(monkeypatch, request):
    monkeypatch.setitem(ENGINE_REGISTRY, "custom",
                        EngineEntry(alias="custom", adapter_class=request.param, kind="sr"))


def test_custom_engine_loads_without_a_thread_count(custom, request):
    if ENGINE_REGISTRY["custom"].adapter_class is _NoOption:
        request.applymarker(pytest.mark.xfail(strict=True, reason="load_* passes num_threads"))
    load_sr("custom")


def test_custom_engine_refuses_a_thread_count(custom, capsys, request):
    if ENGINE_REGISTRY["custom"].adapter_class is _NoOptionWithKwargs:
        request.applymarker(pytest.mark.xfail(strict=True, reason="the value is dropped"))
    with pytest.raises(TypeError, match="num_threads"):
        load_sr("custom", num_threads=2)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["upscale", "in", "out", "--engine", "custom", "--threads", "2"])
    assert exit_info.value.code == 2
    assert "num_threads" in capsys.readouterr().err
