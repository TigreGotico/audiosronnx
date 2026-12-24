"""Export the two MP-SENet checkpoints to ONNX.

The graph maps the compressed magnitude and the phase of the noisy STFT to those of the
clean one, with a free time axis::

    amp[1, 201, T], pha[1, 201, T]  ->  amp_g[1, 201, T], pha_g[1, 201, T]

The source and the checkpoints come from the upstream repository at a pinned commit. Each
``MultiheadAttention`` is replaced by the module in ``_free_attention.py``. The gate is in
``_engine_gate.py``.

Usage, with audiosronnx installed::

    uv pip install torch onnx onnxruntime soundfile joblib matplotlib
    git clone https://github.com/yxlu-0102/MP-SENet
    git -C MP-SENet checkout 89932cfe90d1dacb8e170e4a331d762462c21792
    python conversion/export_mpsenet.py --upstream MP-SENet --out ./out/mpsenet
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch
from _engine_gate import (TorchSession, check_sha256, clips, engine_gate, finish, graph_gate,
                          load_state)
from _free_attention import FreeLengthAttention

from audiosronnx.engines.mpsenet import MPSENetAdapter

UPSTREAM_COMMIT = "89932cfe90d1dacb8e170e4a331d762462c21792"
CHECKPOINTS = {       # engine model -> (file in best_ckpt, sha256, graph file)
    "dns": ("g_best_dns", "97a77ba67c5c484c65363bb703ea85962f773ca0819e22ce81b4ec33db5e7206",
            "mpsenet_dns.onnx"),
    "vb": ("g_best_vb", "aedfb1aa549159f71b39613d94db831dfa983b3a68b0deea02e84e0ad563f4f9",
           "mpsenet.onnx"),
}
TRACE_FRAMES = 161                      # 1 s
LENGTHS = (9, TRACE_FRAMES, 961)        # frames; quadratic memory bounds the longest
NAMES = ["amp", "pha"]


def compressed_spectrum(out) -> np.ndarray:
    """``[amp, pha]`` as real and imaginary parts, so that a phase wrap is not an error."""
    amp, pha = out
    return np.stack([amp * np.cos(pha), amp * np.sin(pha)])


def cases() -> list:
    rng = np.random.default_rng(0)
    return [(f"{t} frames", {
        "amp": rng.uniform(0, 2, (1, 201, t)).astype(np.float32),
        "pha": rng.uniform(-np.pi, np.pi, (1, 201, t)).astype(np.float32)}) for t in LENGTHS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("./out/mpsenet"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    head = subprocess.check_output(["git", "-C", str(a.upstream), "rev-parse", "HEAD"], text=True)
    if head.strip() != UPSTREAM_COMMIT:
        sys.exit(f"{a.upstream} is at {head.strip()}, expected {UPSTREAM_COMMIT}")
    sys.path.insert(0, str(a.upstream.resolve()))
    # models.model imports pesq for its training metric only.
    sys.modules.setdefault("pesq", types.SimpleNamespace(pesq=None))

    from env import AttrDict
    from models.model import MPNet
    from models.transformer import TransformerBlock

    h = AttrDict(json.loads((a.upstream / "best_ckpt" / "config.json").read_text()))

    class Graph(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, amp, pha):
            return self.model(amp, pha)[:2]

    worst = [0, 0]
    for name, (checkpoint, sha256, graph) in CHECKPOINTS.items():
        print(f"== {name}")
        source = a.upstream / "best_ckpt" / checkpoint
        check_sha256(source, sha256)
        model = MPNet(h)
        load_state(model, source, "generator")
        upstream = TorchSession(Graph(model).eval(), NAMES)
        exported = MPNet(h)
        exported.load_state_dict(model.state_dict())
        for block in exported.modules():
            if isinstance(block, TransformerBlock):
                block.attention = FreeLengthAttention(block.attention)
        path = a.out / graph
        dummy = tuple(torch.from_numpy(v) for v in dict(cases())[f"{TRACE_FRAMES} frames"].values())
        torch.onnx.export(
            Graph(exported).eval(), dummy, str(path), input_names=NAMES,
            output_names=["amp_g", "pha_g"],
            dynamic_axes={n: {2: "frames"} for n in [*NAMES, "amp_g", "pha_g"]},
            opset_version=17, do_constant_folding=False, dynamo=False)
        bad_graph = graph_gate(upstream, path, cases(), compressed_spectrum)
        bad_upstream, bad_pinned = engine_gate(
            MPSENetAdapter, {"model": name}, path, upstream, clips(16_000, long_s=6.0))
        worst[0] += bad_graph + bad_upstream
        worst[1] += bad_pinned
    finish([a.out / graph for _, _, graph in CHECKPOINTS.values()], *worst)


if __name__ == "__main__":
    main()
