"""Export MossFormer2_SS_16K (ClearerVoice-Studio) to ONNX.

Two-speaker separation on the waveform. The upstream network maps ``mix[B, T]`` to a list of
two ``[B, T]`` tensors; this script stacks them into one output::

    mix[1, 32000]  ->  sources[1, 2, 32000]

**Fixed window.** MossFormer's group attention reshapes the sequence into fixed groups, and
that reshape captures the traced length, so a dynamic-length graph runs only at its trace
size. The default is 2 s (32000 samples at 16 kHz), the window that upstream decodes with.
The adapter slides that window with a crossfaded overlap.

The graph holds the network only. Peak normalisation before it and the RMS scaling after it,
which upstream's decode loop does, live in the adapter.

Usage::

    python export_mossformer2ss.py --output-dir ./out/mossformer2ss
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

WINDOW = 32_000        # 2 s at 16 kHz


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=WINDOW)
    ap.add_argument("--output-dir", type=Path, default=Path("./out/mossformer2ss"))
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)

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

    wrapped = Wrap(net).eval()
    dummy = torch.randn(1, a.window)
    path = a.output_dir / "mossformer2_ss_16k.onnx"
    torch.onnx.export(
        wrapped, (dummy,), str(path),
        input_names=["mix"], output_names=["sources"],
        dynamic_axes={"mix": {0: "batch"}, "sources": {0: "batch"}},   # batch only
        opset_version=17, do_constant_folding=False, dynamo=False)
    print(f"{path.name}: {params:.1f}M params, {path.stat().st_size / 1e6:.1f} MB "
          f"(fixed {a.window} samples)")

    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for trial in range(3):
        x = np.random.randn(1, a.window).astype(np.float32) * 0.1
        with torch.no_grad():
            ref = wrapped(torch.from_numpy(x)).numpy()
        got = sess.run(None, {"mix": x})[0]
        err = float(np.abs(ref - got).max())
        corr = [float(np.corrcoef(ref[0, i], got[0, i])[0, 1]) for i in range(ref.shape[1])]
        ok = err < 1e-3 and min(corr) > 0.9999
        print(f"  parity trial {trial}: max abs err={err:.2e} "
              f"correlation={corr[0]:.8f}/{corr[1]:.8f} {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
