#!/usr/bin/env python3
"""Check the ``inworld`` engine against the upstream PyTorch pipeline, end to end.

    uv pip install inworld-voice-isolation==1.0.0
    python conversion/check_inworld.py test/resources/speech16k.wav long.wav
    python conversion/check_inworld.py --onnx other_export.onnx long.wav

Runs each recording through upstream ``VoiceIsolator.isolate`` in float32 on the CPU and
through the audiosronnx engine, both to 48 kHz mono, and fails when they differ. Use one
recording longer than 8 s, so the windows and their crossfades are compared too. Upstream
runs first and is freed before the graph loads: each of the two needs several GB.

A recording below 48 kHz has an empty high band. The network normalises each band, so there
it reads the rounding noise of the resampler and of the FFT, and upstream itself moves when
its input moves by a rounding. For such a recording the script renders upstream twice: on
its own resampled audio, and on the engine's, which must agree to ``MAX_RESAMPLE_ERROR`` of
the peak. The limit is then the smaller of ``MIN_SI_SDR_DB`` and the SI-SDR between the two
renders less ``FLOOR_MARGIN_DB``.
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
from _parity import compare, describe, passes, si_sdr  # noqa: E402

from audiosronnx import load_denoise  # noqa: E402
from audiosronnx._kaiser import kaiser_resample  # noqa: E402

UPSTREAM = "inworld/voice-isolator"
UPSTREAM_REVISION = "9b0285b3fe8403aa8e2f1dbb2165a80a4294c970"
CHECKPOINT = "denoiser.safetensors"
MAX_REL_PEAK = 1e-3
MIN_SI_SDR_DB = 70.0
MAX_RESAMPLE_ERROR = 2e-5
FLOOR_MARGIN_DB = 3.0


def resample_both(x: np.ndarray, sr: int) -> tuple:
    """``x`` at 48 kHz from the engine's resampler, and its distance from upstream's.

    The distance is the maximum error relative to the peak of ``x``.
    """
    import torch
    from inworld.voice_isolation import audio

    ours = kaiser_resample(x, sr, 48000, lowpass_filter_width=64, rolloff=0.9475937167399596)
    theirs = audio.resample(torch.from_numpy(x), sr, 48000).numpy()
    return ours, float(np.abs(theirs - ours).max() / max(np.abs(x).max(), 1e-12))


def render_upstream(checkpoint: str, clips: list) -> list:
    """For each clip: the upstream voice and the SI-SDR the engine must reach."""
    from inworld.voice_isolation import VoiceIsolator

    isolator = VoiceIsolator(checkpoint, device="cpu")
    out = []
    for x, sr in clips:
        start = time.perf_counter()
        voice = np.asarray(isolator.isolate(x, sr, output_sample_rate=48000))
        print(f"upstream: {x.size / sr:.2f} s of audio in {time.perf_counter() - start:.1f} s",
              flush=True)
        limit = MIN_SI_SDR_DB
        if sr < 48000:
            ours, error = resample_both(x, sr)
            assert error <= MAX_RESAMPLE_ERROR, f"the resamplers differ by {error:.1e}"
            floor = si_sdr(voice, np.asarray(isolator.isolate(ours, 48000)))
            print(f"upstream against itself, resampled audio {error:.1e} apart: {floor:.1f} dB",
                  flush=True)
            limit = float(np.min([limit, floor - FLOOR_MARGIN_DB]))  # keeps a NaN
        out.append((voice, limit))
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
    for path, (x, sr), (ref, limit) in zip(args.wav, clips, refs):
        start = time.perf_counter()
        got, _ = engine.denoise(x, sr)
        took = time.perf_counter() - start
        assert got.shape == ref.shape, (path, got.shape, ref.shape)
        m = compare(ref, got)
        good = passes(m, MAX_REL_PEAK, limit)
        ok &= good
        print(f"{'ok  ' if good else 'FAIL'} {Path(path).name} {x.size / sr:.2f} s at {sr} Hz: "
              f"{describe(m)} (limit {limit:.1f} dB) corr={np.corrcoef(ref, got)[0, 1]:.9f}; "
              f"engine took {took:.1f} s",
              flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
