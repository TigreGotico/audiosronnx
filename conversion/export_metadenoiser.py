"""Export the Facebook/Meta Research denoiser (dns48 / dns64 / master64) to ONNX.

A causal Demucs working on the waveform: convolutional encoder/decoder around an LSTM
bottleneck, with no spectral front-end. Amplitude normalisation and the internal length
padding live inside ``forward``, so the exported graph is self-contained.

**Fixed window.** ``Demucs.valid_length`` computes its padding from the input length with
Python arithmetic, which the tracer bakes in. A dynamic-length export is correct only at
the length it was traced at — measured max abs err 3.6e-07 at the traced length and ~1.0
elsewhere, with the output shape frozen. These graphs are therefore exported at a fixed
10 s window and the adapter slides that window with a crossfaded overlap.

The script exits non-zero when a graph does not match torch.

The weights are **CC-BY-NC-4.0**.

Usage::

    python export_metadenoiser.py --output-dir ./out/metadenoiser
    python export_metadenoiser.py --models master64 --output-dir ./out/metadenoiser
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from _parity import compare, describe, passes

WINDOW = 160_000        # 10 s at 16 kHz
# The gate of export_mossformer2ss.py, which states the measurements behind it. master64
# measures SI-SDR >= 99 dB and error <= 2e-5 of the peak.
REL_PEAK = 1e-3
MIN_SI_SDR_DB = 70.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=Path("./out/metadenoiser"))
    ap.add_argument("--window", type=int, default=WINDOW)
    ap.add_argument("--models", nargs="+", default=["dns64", "dns48", "master64"],
                    choices=["dns64", "dns48", "master64"])
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)

    from denoiser import pretrained

    failed = 0

    for name in a.models:
        loader = getattr(pretrained, name)
        model = loader().eval()
        params = sum(p.numel() for p in model.parameters()) / 1e6
        dummy = torch.randn(1, 1, a.window)
        path = a.output_dir / f"{name}.onnx"
        torch.onnx.export(
            model, (dummy,), str(path),
            input_names=["noisy"], output_names=["enhanced"],
            dynamic_axes={"noisy": {0: "batch"}, "enhanced": {0: "batch"}},
            opset_version=17, do_constant_folding=False, dynamo=False)
        print(f"{name}: {params:.1f}M params, {path.stat().st_size / 1e6:.1f} MB")

        import onnxruntime as ort

        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(0)
        for trial, n in enumerate((a.window, a.window, 50_000, 120_000)):
            # full windows, then short chunks zero-padded as the adapter's last window is
            x = np.zeros((1, 1, a.window), dtype=np.float32)
            x[..., :n] = rng.standard_normal(n)
            with torch.no_grad():
                ref = model(torch.from_numpy(x)).numpy()
            m = compare(ref, sess.run(None, {"noisy": x})[0])
            ok = passes(m, REL_PEAK, MIN_SI_SDR_DB)
            failed += not ok
            print(f"  parity trial {trial} ({n} samples): {describe(m)} {'PASS' if ok else 'FAIL'}")
    if failed:
        sys.exit(f"parity FAILED on {failed} input(s)")
    print("parity PASSED")


if __name__ == "__main__":
    main()
