"""Export MossFormer2_SS_16K (ClearerVoice-Studio) to ONNX.

Two-speaker separation on the waveform. The upstream network maps ``mix[B, T]`` to a list of
two ``[B, T]`` tensors; this script stacks them into one output::

    mix[1, 32000]  ->  sources[1, 2, 32000]

**Fixed window.** MossFormer's group attention reshapes the sequence into fixed groups, and
that reshape captures the traced length, so a dynamic-length graph runs only at its trace
size. The default is 2 s (32000 samples at 16 kHz), the window that upstream decodes with.
The adapter slides that window with a crossfaded overlap and zero-pads the last window.

**GroupNorm.** Each ``GroupNorm(1, C)`` is exported as :class:`StableGroupNorm`, the same
function written so that ONNX Runtime computes its statistics in fp32 without a large
error; see the class for the measurement.

The graph holds the network only. Peak normalisation before it and the RMS scaling after it,
which upstream's decode loop does, live in the adapter.

**Parity.** The script exits non-zero when the graph does not match torch. The inputs are
peak-normalised, as the adapter feeds them, and include short chunks zero-padded to the
window, as the adapter's last window is. The tolerance is relative to the peak of the torch
output, plus a floor on the SI-SDR of the ONNX output against torch (see ``REL_PEAK``).

Usage::

    python export_mossformer2ss.py --output-dir ./out/mossformer2ss
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
from _parity import compare, describe, passes

WINDOW = 32_000        # 2 s at 16 kHz
SR = 16_000
REL_PEAK = 1e-4
MIN_SI_SDR_DB = 60.0


class StableGroupNorm(torch.nn.Module):
    """``nn.GroupNorm(1, C)`` on ``[B, C, L]`` with a two-pass, two-stage reduction.

    The stock export normalises all ``C * L`` (2 M) values in one ONNX reduction, and ONNX
    Runtime's fp32 statistics over that many values are off by ~1e-3 relative, against
    ~1e-6 for torch. Reducing over time first, then over channels, and subtracting the
    mean before the variance keeps each sum short and free of cancellation.
    """

    def __init__(self, gn: torch.nn.GroupNorm):
        super().__init__()
        self.eps = gn.eps
        self.weight = gn.weight
        self.bias = gn.bias

    def forward(self, x):
        mean = x.mean(dim=2, keepdim=True).mean(dim=1, keepdim=True)
        xc = x - mean
        var = (xc * xc).mean(dim=2, keepdim=True).mean(dim=1, keepdim=True)
        return xc / torch.sqrt(var + self.eps) * self.weight[:, None] + self.bias[:, None]


def stable_group_norms(module: torch.nn.Module) -> int:
    """Replace each ``GroupNorm(1, C)`` in ``module`` in place; returns the count."""
    count = 0
    for name, child in module.named_children():
        if isinstance(child, torch.nn.GroupNorm) and child.num_groups == 1:
            setattr(module, name, StableGroupNorm(child))
            count += 1
        else:
            count += stable_group_norms(child)
    return count


def test_inputs(window: int) -> list:
    """``(name, mix[1, window])`` pairs, each peak-normalised like the adapter's input."""
    rng = np.random.default_rng(0)
    t = np.arange(window) / SR
    voices = sum(np.sin(2 * np.pi * k * f0 * t + 3 * np.sin(2 * np.pi * 5 * t)) / k
                 * (1 + np.sin(2 * np.pi * am * t)) for f0, am in ((120, 3), (210, 4))
                 for k in range(1, 8))
    cases = [("noise", rng.standard_normal(window)), ("two harmonic voices", voices)]
    for n in (12_000, 24_000):              # the adapter's zero-padded last window
        cases.append((f"{n} samples zero-padded", np.pad(rng.standard_normal(n), (0, window - n))))
    return [(name, (x / np.abs(x).max())[None].astype(np.float32)) for name, x in cases]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=WINDOW)
    ap.add_argument("--output-dir", type=Path, default=Path("./out/mossformer2ss"))
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    original = torch.load
    torch.load = lambda *args, **kw: original(*args, **{**kw, "map_location": "cpu"})
    torch.nn.Module.cuda = lambda self, *args, **kw: self
    torch.Tensor.cuda = lambda self, *args, **kw: self

    from clearvoice import ClearVoice

    cv = ClearVoice(task="speech_separation", model_names=["MossFormer2_SS_16K"])
    net = cv.models[0].model.eval()
    params = sum(p.numel() for p in net.parameters()) / 1e6

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, mix):
            return torch.stack(self.m(mix), dim=1)

    wrapped = Wrap(net).eval()               # the upstream reference
    exported = copy.deepcopy(wrapped)
    replaced = stable_group_norms(exported)
    dummy = torch.randn(1, a.window)
    with torch.no_grad():
        print(f"replaced {replaced} GroupNorm(1, C); torch with them vs upstream torch: "
              f"{describe(compare(wrapped(dummy).numpy(), exported(dummy).numpy()))}")
    path = a.output_dir / "mossformer2_ss_16k.onnx"
    torch.onnx.export(
        exported, (dummy,), str(path),
        input_names=["mix"], output_names=["sources"],
        dynamic_axes={"mix": {0: "batch"}, "sources": {0: "batch"}},   # batch only
        opset_version=17, do_constant_folding=False, dynamo=False)
    print(f"{path.name}: {params:.1f}M params, {path.stat().st_size / 1e6:.1f} MB "
          f"(fixed {a.window} samples)")

    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    plain = ort.SessionOptions()
    plain.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess_plain = ort.InferenceSession(str(path), plain, providers=["CPUExecutionProvider"])
    try:
        wrapped64 = copy.deepcopy(wrapped).double()
    except Exception as exc:  # noqa: BLE001 - diagnostic only
        print(f"  no float64 reference: {exc}")
        wrapped64 = None

    failed = 0
    for name, x in test_inputs(a.window):
        with torch.no_grad():
            ref = wrapped(torch.from_numpy(x)).numpy()
        m = compare(ref, sess.run(None, {"mix": x})[0])
        ok = passes(m, REL_PEAK, MIN_SI_SDR_DB)
        failed += not ok
        print(f"  parity [{name}]: {describe(m)} {'PASS' if ok else 'FAIL'}")
        print(f"    ORT without graph optimisation: "
              f"{describe(compare(ref, sess_plain.run(None, {'mix': x})[0]))}")
        if wrapped64 is not None:
            try:
                with torch.no_grad():
                    ref64 = wrapped64(torch.from_numpy(x).double()).numpy()
                print(f"    torch fp32 vs torch fp64 (fp32 noise floor): {describe(compare(ref64, ref))}")
                print(f"    ONNX vs torch fp64: {describe(compare(ref64, sess.run(None, {'mix': x})[0]))}")
            except Exception as exc:  # noqa: BLE001 - diagnostic only
                print(f"    no float64 reference: {exc}")
                wrapped64 = None

    probe_dynamic_length(wrapped, exported, a.window, a.output_dir / "probe_dynamic.onnx")
    if failed:
        sys.exit(f"parity FAILED on {failed} input(s)")
    print("parity PASSED")


def probe_dynamic_length(wrapped, exported, window: int, path: Path) -> None:
    """Report how a time-dynamic export behaves at lengths other than the trace length."""
    import onnxruntime as ort

    try:
        torch.onnx.export(
            exported, (torch.randn(1, window),), str(path),
            input_names=["mix"], output_names=["sources"],
            dynamic_axes={"mix": {0: "batch", 1: "time"}, "sources": {0: "batch", 2: "time"}},
            opset_version=17, do_constant_folding=False, dynamo=False)
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(1)
        for n in (24_000, 48_000):
            x = rng.standard_normal((1, n))
            x = (x / np.abs(x).max()).astype(np.float32)
            with torch.no_grad():
                ref = wrapped(torch.from_numpy(x)).numpy()
            try:
                got = sess.run(None, {"mix": x})[0]
                info = describe(compare(ref, got)) if got.shape == ref.shape else f"shape {got.shape} != {ref.shape}"
            except Exception as exc:  # noqa: BLE001 - reported, not raised
                info = f"ORT error: {str(exc).splitlines()[0][:200]}"
            print(f"  dynamic-length probe (traced at {window}) at {n} samples: {info}")
    except Exception as exc:  # noqa: BLE001 - the probe is informational
        print(f"  dynamic-length probe failed: {exc}")
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
