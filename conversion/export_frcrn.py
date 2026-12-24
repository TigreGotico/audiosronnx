"""Export FRCRN_SE_16K (ClearerVoice-Studio) to ONNX.

The graph holds the STFT, the two UNets and the inverse STFT, with a free time axis::

    noisy[1, T]  ->  enhanced[1, T']

The level normalisation and the padding of upstream live in the engine. The network comes
from the ``clearvoice`` package, and the checkpoint from a pinned Hub revision. The gate is
in ``_engine_gate.py``.

Usage, with audiosronnx installed::

    uv pip install torch onnx onnxruntime soundfile huggingface_hub clearvoice==0.1.2
    python conversion/export_frcrn.py --out ./out/frcrn
"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from _engine_gate import (TorchSession, check_sha256, clips, engine_gate, finish, graph_gate,
                          load_state)
from huggingface_hub import hf_hub_download

from audiosronnx.engines.frcrn import FRCRNAdapter

CHECKPOINT_REPO = "alibabasglab/FRCRN_SE_16K"
CHECKPOINT_REVISION = "3766e6a64b0d8cb58f08d913d617bf129f11ed53"
CHECKPOINT_SHA256 = "b22256adbb91b68cf5a3db8f6657a4fb17066eecd5f069803e59c186c1cf3ebb"
TRACE = 48_000                                  # 3 s
LENGTHS = (4_000, 16_000, TRACE, 480_000)       # 0.25 s to 30 s


def cases() -> list:
    rng = np.random.default_rng(0)
    return [(f"{n} samples", {"noisy": (0.1 * rng.standard_normal((1, n))).astype(np.float32)})
            for n in LENGTHS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("./out/frcrn"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    from clearvoice.models.frcrn_se.frcrn import FRCRN_SE_16K

    source = hf_hub_download(CHECKPOINT_REPO, "last_best_checkpoint.pt",
                             revision=CHECKPOINT_REVISION)
    check_sha256(source, CHECKPOINT_SHA256)
    # config/inference/FRCRN_SE_16K.yaml of upstream
    net = FRCRN_SE_16K(SimpleNamespace(win_len=640, win_inc=320, fft_len=640,
                                       win_type="hanning")).model
    load_state(net, source, "model")

    class Graph(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, noisy):
            return self.model(noisy)[1][0].unsqueeze(0)

    graph = Graph(net).eval()
    upstream = TorchSession(graph, ["noisy"])
    path = a.out / "frcrn.onnx"
    torch.onnx.export(
        graph, (torch.from_numpy(dict(cases())[f"{TRACE} samples"]["noisy"]),), str(path),
        input_names=["noisy"], output_names=["enhanced"],
        dynamic_axes={"noisy": {1: "time"}, "enhanced": {1: "time"}},
        opset_version=17, do_constant_folding=False, dynamo=False)
    bad_graph = graph_gate(upstream, path, cases())
    bad_upstream, bad_pinned = engine_gate(FRCRNAdapter, {}, path, upstream,
                                           clips(16_000, long_s=30.0))
    finish([path], bad_graph + bad_upstream, bad_pinned)


if __name__ == "__main__":
    main()
