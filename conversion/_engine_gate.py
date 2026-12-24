"""Gate for a waveform denoiser graph made by a script in this folder.

The gate is applied to the graph against the upstream torch module, and through the engine
against both that module and the graph that the engine pins.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch
from _parity import compare, describe, passes

REL_PEAK = 1e-3
MIN_SI_SDR_DB = 70.0
SPEECH = Path(__file__).parent.parent / "test" / "resources" / "speech16k.wav"


def check_sha256(path, expected: str) -> None:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        sys.exit(f"{path}: sha256 {digest.hexdigest()}, expected {expected}")


def load_state(model: torch.nn.Module, path, key: str) -> None:
    """Load ``checkpoint[key]`` into ``model`` with ``weights_only``; every tensor must be there."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in checkpoint.get(key, checkpoint).items()}
    missing = [k for k in model.state_dict() if k not in state]
    if missing:
        sys.exit(f"{path}: {len(missing)} tensors are missing, first {missing[:5]}")
    model.load_state_dict({k: state[k] for k in model.state_dict()})


class TorchSession:
    """Has the ``run`` and ``get_inputs`` of an onnxruntime session, and runs torch."""

    def __init__(self, module: torch.nn.Module, input_names: list):
        self.module = module
        self.input_names = input_names

    def get_inputs(self):
        return [SimpleNamespace(name=n) for n in self.input_names]

    def run(self, _, feeds):
        with torch.no_grad():
            out = self.module(*(torch.from_numpy(np.ascontiguousarray(feeds[n]))
                                for n in self.input_names))
        return [o.numpy() for o in (out if isinstance(out, tuple) else (out,))]


def _check(label: str, ref, got) -> bool:
    """Print one comparison; ``got`` is a callable, so that a runtime error is a failure."""
    try:
        value = got()
        if value.shape != ref.shape:
            raise ValueError(f"shape {value.shape}, expected {ref.shape}")
        m = compare(ref.ravel(), value.ravel())
    except Exception as exc:  # noqa: BLE001 - reported as a failed case
        print(f"  {label}: ERROR {str(exc).splitlines()[0][:200]} FAIL")
        return False
    finite = np.isfinite(ref).all() and np.isfinite(value).all()
    ok = finite and passes(m, REL_PEAK, MIN_SI_SDR_DB)
    print(f"  {label}: {describe(m)} {'PASS' if ok else 'FAIL'}")
    return ok


def graph_gate(upstream: TorchSession, path: Path, cases: list, signal=lambda out: out[0]) -> int:
    """Compare the graph at ``path`` with torch on each ``(name, feeds)``; returns failures."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return sum(not _check(f"graph vs torch [{name}]", signal(upstream.run(None, feeds)),
                          lambda f=feeds: signal(sess.run(None, f)))
               for name, feeds in cases)


def clips(sample_rate: int, long_s: float) -> list:
    """``(name, audio, rate)``: the loudest speech at three lengths, and noise at the engine rate."""
    speech, sr = sf.read(SPEECH, dtype="float32")
    energy = np.convolve(speech ** 2, np.ones(sr // 10), mode="valid")
    start = int(energy.argmax())
    out = [(f"speech {s} s", np.resize(np.roll(speech, -start), int(sr * s)), sr)
           for s in (0.1, 2.0, long_s)]
    noise = np.random.default_rng(0).standard_normal(sample_rate * 3).astype(np.float32)
    out.append(("noise 3 s", 0.3 * noise / np.abs(noise).max(), sample_rate))
    return out


def engine_gate(engine_class, engine_kw: dict, path: Path, upstream: TorchSession,
                inputs: list) -> tuple:
    """Run the engine with torch, the new graph and the pinned graph; returns the failures."""
    new = engine_class(onnx_path=str(path), **engine_kw)
    pinned = engine_class(**engine_kw)
    torch_engine = engine_class(onnx_path=str(path), **engine_kw)
    torch_engine._ensure_models()
    torch_engine._sess = upstream
    bad_upstream = bad_pinned = 0
    for name, audio, sr in inputs:
        got = new._denoise_array(audio, sr)
        bad_upstream += not _check(f"engine, new vs torch [{name}]",
                                   torch_engine._denoise_array(audio, sr), lambda: got)
        bad_pinned += not _check(f"engine, new vs pinned graph [{name}]",
                                 pinned._denoise_array(audio, sr), lambda: got)
    return bad_upstream, bad_pinned


def finish(paths: list, bad_upstream: int, bad_pinned: int) -> None:
    """Print each size and sum; exit 1 on an upstream failure, 2 on a pinned one."""
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"{path.name}: {path.stat().st_size} bytes, sha256 {digest}")
    if bad_upstream:
        print(f"FAILED against upstream torch in {bad_upstream} case(s)")
        sys.exit(1)
    if bad_pinned:
        print(f"passes against upstream; differs from the pinned graph in {bad_pinned} case(s): "
              "do not repin")
        sys.exit(2)
    print("PASSED")
