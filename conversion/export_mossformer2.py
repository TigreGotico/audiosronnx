"""Export MossFormer2_SE_48K (ClearerVoice-Studio) to ONNX.

The graph holds the mask network only, with a free time axis::

    fbank[1, T, 180]  ->  mask[1, T, 961]

The filterbank, the STFT and the windows of long inputs live in the engine. The network
comes from the ``clearvoice`` package, and the checkpoint from a pinned Hub revision.
Constant folding is off: it writes the traced length into the graph. The gate is in
``_engine_gate.py``.

Usage, with audiosronnx installed::

    uv pip install torch onnx onnxruntime soundfile huggingface_hub clearvoice==0.1.2
    python conversion/export_mossformer2.py --out ./out/mossformer2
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

from audiosronnx.engines.mossformer2 import MossFormer2Adapter

CHECKPOINT_REPO = "alibabasglab/MossFormer2_SE_48K"
CHECKPOINT_REVISION = "eff8c97925c8bec812af707814b3e5d777fd4503"
CHECKPOINT_SHA256 = "03692b9f773bbd6bb43b9c5a41f96b1e28affd66e13796b7bec66ad3d8b227c6"
TRACE = 500                             # frames, 4 s
LENGTHS = (16, TRACE, 2000)             # frames; 2000 is 16 s


def cases() -> list:
    rng = np.random.default_rng(0)
    return [(f"{t} frames", {"fbank": (5 * rng.standard_normal((1, t, 180))).astype(np.float32)})
            for t in LENGTHS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("./out/mossformer2"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    from clearvoice.models.mossformer2_se.mossformer2_se_wrapper import MossFormer2_SE_48K

    source = hf_hub_download(CHECKPOINT_REPO, "last_best_checkpoint.pt",
                             revision=CHECKPOINT_REVISION)
    check_sha256(source, CHECKPOINT_SHA256)
    net = MossFormer2_SE_48K(SimpleNamespace()).model
    load_state(net, source, "model")

    class Graph(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, fbank):
            return self.model(fbank)[0]

    graph = Graph(net).eval()
    upstream = TorchSession(graph, ["fbank"])
    path = a.out / "mossformer2_48k.onnx"
    torch.onnx.export(
        graph, (torch.from_numpy(dict(cases())[f"{TRACE} frames"]["fbank"]),), str(path),
        input_names=["fbank"], output_names=["mask"],
        dynamic_axes={"fbank": {1: "frames"}, "mask": {1: "frames"}},
        opset_version=17, do_constant_folding=False, dynamo=False)
    bad_graph = graph_gate(upstream, path, cases())
    bad_upstream, bad_pinned = engine_gate(MossFormer2Adapter, {}, path, upstream,
                                           clips(48_000, long_s=15.0))
    finish([path], bad_graph + bad_upstream, bad_pinned)


if __name__ == "__main__":
    main()
