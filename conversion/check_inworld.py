#!/usr/bin/env python3
"""Check the ``inworld`` engine against the upstream PyTorch pipeline, end to end.

    uv pip install inworld-voice-isolation==1.0.0
    python conversion/check_inworld.py test/resources/speech16k.wav long.wav
    python conversion/check_inworld.py --onnx other_export.onnx long.wav

Runs each recording through upstream ``VoiceIsolator.isolate`` in float32 on the CPU and
through the audiosronnx engine, both to 48 kHz mono, and fails when they differ. Use one
recording longer than 8 s, so the windows and their crossfades are compared too. Upstream
runs first and is freed before the graph loads: each of the two needs several GB.
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).parent))
from _parity import compare, describe, passes  # noqa: E402

from audiosronnx import load_denoise  # noqa: E402

UPSTREAM = "inworld/voice-isolator"
UPSTREAM_REVISION = "9b0285b3fe8403aa8e2f1dbb2165a80a4294c970"
CHECKPOINT = "denoiser.safetensors"
MAX_REL_PEAK = 1e-3
MIN_SI_SDR_DB = 70.0


def render_upstream(checkpoint: str, clips: list) -> list:
    from inworld.voice_isolation import VoiceIsolator

    isolator = VoiceIsolator(checkpoint, device="cpu")
    out = []
    for x, sr in clips:
        start = time.perf_counter()
        out.append(np.asarray(isolator.isolate(x, sr, output_sample_rate=48000)))
        print(f"upstream: {x.size / sr:.2f} s of audio in {time.perf_counter() - start:.1f} s")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav", nargs="+", help="recordings at any rate")
    ap.add_argument("--checkpoint", help=f"local {CHECKPOINT} (default: the pinned download)")
    ap.add_argument("--onnx", help="local graph (default: the graph the engine pins)")
    args = ap.parse_args()

    checkpoint = args.checkpoint or hf_hub_download(
        UPSTREAM, CHECKPOINT, revision=UPSTREAM_REVISION)
    clips = []
    for path in args.wav:
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        clips.append((x.mean(1), sr))
    refs = render_upstream(checkpoint, clips)
    gc.collect()

    engine = load_denoise("inworld", onnx_path=args.onnx)
    ok = True
    for path, (x, sr), ref in zip(args.wav, clips, refs):
        start = time.perf_counter()
        got, _ = engine.denoise(x, sr)
        took = time.perf_counter() - start
        assert got.shape == ref.shape, (path, got.shape, ref.shape)
        m = compare(ref, got)
        good = passes(m, MAX_REL_PEAK, MIN_SI_SDR_DB)
        ok &= good
        print(f"{'ok  ' if good else 'FAIL'} {Path(path).name} {x.size / sr:.2f} s at {sr} Hz: "
              f"{describe(m)} corr={np.corrcoef(ref, got)[0, 1]:.9f}; engine took {took:.1f} s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
