#!/usr/bin/env python3
"""Export Inworld's Voice Isolator v1 (offline model) to ONNX with a free time axis.

    uv pip install inworld-voice-isolation==1.0.0
    python conversion/export_inworld.py --out inworld_voice_isolator_v1.onnx

The graph holds the network. The STFT and the iSTFT stay outside it::

    spectrum[1, 1025, T, 2]  ->  correction[1, 1025, T, 2]      (real, imag)

The weights come from ``denoiser.safetensors`` of ``inworld/voice-isolator`` (Apache-2.0)
at a pinned revision, so no pickle is loaded. The selective scan of Mamba is a loop over
time. It is scripted, so that it becomes an ONNX ``Loop`` and is not unrolled to the traced
length. ``check_inworld.py --onnx <graph> <recordings>`` compares the graph with upstream.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import List, Optional

import torch
from huggingface_hub import hf_hub_download
from inworld.voice_isolation import VoiceIsolator, model, scan

sys.path.insert(0, str(Path(__file__).parent))
from check_inworld import CHECKPOINT, UPSTREAM, UPSTREAM_REVISION  # noqa: E402

CHECKPOINT_SHA256 = "647335a6aeb4dc706b895532c209d51e0e84a4849d17b339f00d4392a050ae53"


@torch.jit.script
def scan_states(drive: torch.Tensor, delta: torch.Tensor, a: torch.Tensor,
                b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """``drive`` and ``delta`` are [batch, frames, channels], ``b`` and ``c`` [batch, frames, state]."""
    h = torch.zeros(drive.size(0), drive.size(2), a.size(1))
    outputs: List[torch.Tensor] = []
    for t in range(drive.size(1)):
        h = torch.exp(delta[:, t, :, None] * a) * h + drive[:, t, :, None] * b[:, t, None, :]
        outputs.append((h * c[:, t, None, :]).sum(-1))
    return torch.stack(outputs, 1)


def selective_scan(u: torch.Tensor, delta: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
                   c: torch.Tensor, d: torch.Tensor, z: torch.Tensor,
                   state: Optional[torch.Tensor] = None):
    """Upstream's ``scan.selective_scan`` from a zero state. The offline model drops the final state."""
    y = scan_states(delta * u, delta, a, b, c) + u * d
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
        )
    with args.out.open("rb") as f:
        print(f"{args.out}: {args.out.stat().st_size} bytes, sha256 {hashlib.file_digest(f, 'sha256').hexdigest()}")


if __name__ == "__main__":
    main()
