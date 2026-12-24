#!/usr/bin/env python3
"""Export Inworld's Voice Isolator v1 (offline model) to ONNX with a free time axis.

    uv pip install inworld-voice-isolation==1.0.0
    python conversion/export_inworld.py --out inworld_voice_isolator_v1.onnx

The graph holds the network. The STFT and the iSTFT stay outside it::

    spectrum[1, 1025, T, 2]  ->  correction[1, 1025, T, 2]      (real, imag)

The weights come from ``denoiser.safetensors`` of ``inworld/voice-isolator`` (Apache-2.0)
at a pinned revision, so no pickle is loaded. The selective scan of Mamba is a loop over
time. It becomes an ONNX ``Scan`` that carries the state only, so the graph is not unrolled
to the traced length. ``check_inworld.py --onnx <graph> <recordings>`` compares the graph with upstream.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Optional

import onnx
import torch
from huggingface_hub import hf_hub_download
from inworld.voice_isolation import VoiceIsolator, model, scan
from onnx import TensorProto, helper

sys.path.insert(0, str(Path(__file__).parent))
from check_inworld import CHECKPOINT, UPSTREAM, UPSTREAM_REVISION  # noqa: E402

CHECKPOINT_SHA256 = "647335a6aeb4dc706b895532c209d51e0e84a4849d17b339f00d4392a050ae53"


class ScanStates(torch.autograd.Function):
    """``h = exp(delta a) h + drive b`` over the frames; returns ``sum(h c)`` of each frame.

    ``delta`` and ``drive`` are [batch, frames, channels], ``a`` is [channels, state], ``b``
    and ``c`` are [batch, frames, state]. The export writes one placeholder node, which
    :func:`write_scans` turns into an ONNX ``Scan``.
    """

    @staticmethod
    def forward(ctx, delta, drive, a, b, c):
        h = delta.new_zeros(delta.size(0), delta.size(2), a.size(1))
        outputs = []
        for t in range(delta.size(1)):
            h = torch.exp(delta[:, t, :, None] * a) * h + drive[:, t, :, None] * b[:, t, None, :]
            outputs.append((h * c[:, t, None, :]).sum(-1))
        return torch.stack(outputs, 1)

    @staticmethod
    def symbolic(g, delta, drive, a, b, c):
        out = g.op("audiosronnx::SelectiveScan", delta, drive, a, b, c)
        return out.setType(delta.type())


def scan_nodes(delta: str, drive: str, a: str, b: str, c: str, out: str) -> list:
    """The nodes of one scan. The state is the only carried value of the ``Scan``."""
    node = helper.make_node
    body = [
        node("Unsqueeze", ["delta_t", "last"], ["step"]),
        node("Mul", ["step", a], ["rate"]),
        node("Exp", ["rate"], ["decay"]),
        node("Mul", ["decay", "h"], ["kept"]),
        node("Unsqueeze", ["drive_t", "last"], ["drive_col"]),
        node("Unsqueeze", ["b_t", "first"], ["b_row"]),
        node("Mul", ["drive_col", "b_row"], ["added"]),
        node("Add", ["kept", "added"], ["h_out"]),
        node("Unsqueeze", ["c_t", "first"], ["c_row"]),
        node("Mul", ["h_out", "c_row"], ["read"]),
        node("ReduceSum", ["read", "last"], ["y_t"], keepdims=0),
    ]
    value = lambda name, *dims: helper.make_tensor_value_info(name, TensorProto.FLOAT, list(dims))
    graph = helper.make_graph(
        [_rename(n, out) for n in body], out + "_body",
        [value(out + "/h", "B", "C", "N"), value(out + "/delta_t", "B", "C"),
         value(out + "/drive_t", "B", "C"), value(out + "/b_t", "B", "N"),
         value(out + "/c_t", "B", "N")],
        [value(out + "/h_out", "B", "C", "N"), value(out + "/y_t", "B", "C")],
        [helper.make_tensor(out + "/first", TensorProto.INT64, [1], [1]),
         helper.make_tensor(out + "/last", TensorProto.INT64, [1], [-1])])
    return [
        node("Shape", [delta], [out + "/batch"], start=0, end=1),
        node("Shape", [a], [out + "/state_shape"]),
        node("Concat", [out + "/batch", out + "/state_shape"], [out + "/h_shape"], axis=0),
        node("ConstantOfShape", [out + "/h_shape"], [out + "/h0"]),
        node("Scan", [out + "/h0", delta, drive, b, c], [out + "/h_last", out], body=graph,
             num_scan_inputs=4, scan_input_axes=[1, 1, 1, 1], scan_output_axes=[1]),
    ]


def _rename(node, prefix: str):
    """Prefix the names that are local to a scan body; the outer ``a`` keeps its name."""
    local = {"delta_t", "drive_t", "b_t", "c_t", "h", "h_out", "y_t", "first", "last", "step",
             "rate", "decay", "kept", "drive_col", "b_row", "added", "c_row", "read"}
    for names in (node.input, node.output):
        for i, name in enumerate(names):
            if name in local:
                names[i] = f"{prefix}/{name}"
    return node


def write_scans(path: Path) -> int:
    """Replace each placeholder node of the graph at ``path``; returns the count."""
    proto = onnx.load(str(path))
    nodes, count = [], 0
    for n in proto.graph.node:
        if n.op_type == "SelectiveScan":
            nodes += scan_nodes(*n.input, n.output[0])
            count += 1
        else:
            nodes.append(n)
    del proto.graph.node[:]
    proto.graph.node.extend(nodes)
    domains = [o for o in proto.opset_import if o.domain != "audiosronnx"]
    del proto.opset_import[:]
    proto.opset_import.extend(domains)
    onnx.checker.check_model(proto)
    onnx.save(proto, str(path))
    return count


def selective_scan(u: torch.Tensor, delta: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
                   c: torch.Tensor, d: torch.Tensor, z: torch.Tensor,
                   state: Optional[torch.Tensor] = None):
    """Upstream's ``scan.selective_scan`` from a zero state. The offline model drops the final state."""
    y = ScanStates.apply(delta, delta * u, a, b, c) + u * d
    return y * torch.nn.functional.silu(z), None


class Correction(torch.nn.Module):
    """``VoiceIsolatorNetwork`` between the STFT and the iSTFT, in real arithmetic."""

    def __init__(self, network: model.VoiceIsolatorNetwork):
        super().__init__()
        self.network = network

    def forward(self, spectrum: torch.Tensor) -> torch.Tensor:
        net = self.network
        components = spectrum.permute(0, 2, 1, 3)
        features = torch.stack(
            [encoder(components[:, :, start:end].flatten(2))
             for (start, end), encoder in zip(net.edges, net.encoders)], dim=1)
        features = features + net.band_embedding[None, :, None]
        for block in net.blocks:
            features = block(features, False)
        raw = net.denoise_decoder(features)

        re, im = spectrum[..., 0], spectrum[..., 1]
        mask = 2 * torch.tanh(raw[..., :2])
        masked = torch.stack([re * mask[..., 0] - im * mask[..., 1],
                              re * mask[..., 1] + im * mask[..., 0]], dim=-1)
        magnitude = torch.sqrt(re * re + im * im)
        return masked + model.bounded_correction(raw[..., 2:], magnitude, net.config.correction_bound)


def load_network(checkpoint: str) -> model.VoiceIsolatorNetwork:
    with open(checkpoint, "rb") as f:
        found = hashlib.file_digest(f, "sha256").hexdigest()
    if found != CHECKPOINT_SHA256:
        raise SystemExit(f"{CHECKPOINT} has SHA-256 {found}, expected {CHECKPOINT_SHA256}")
    network = VoiceIsolator(checkpoint, device="cpu").model
    assert network.offline and not network.config.lookahead_frames_choices
    return network


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("inworld_voice_isolator_v1.onnx"))
    args = ap.parse_args()

    network = load_network(hf_hub_download(UPSTREAM, CHECKPOINT, revision=UPSTREAM_REVISION))
    scan.selective_scan = selective_scan
    spectrum = torch.randn(1, network.config.n_fft // 2 + 1, 101, 2,
                           generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        torch.onnx.export(
            Correction(network).eval(), (spectrum,), str(args.out),
            input_names=["spectrum"], output_names=["correction"],
            dynamic_axes={"spectrum": {2: "frames"}, "correction": {2: "frames"}},
            opset_version=17, do_constant_folding=False, dynamo=False,
            custom_opsets={"audiosronnx": 1},
        )
    print(f"{write_scans(args.out)} scans written")
    with args.out.open("rb") as f:
        print(f"{args.out}: {args.out.stat().st_size} bytes, sha256 {hashlib.file_digest(f, 'sha256').hexdigest()}")


if __name__ == "__main__":
    main()
