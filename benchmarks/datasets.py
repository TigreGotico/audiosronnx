"""Gold sets and seeded degradations for the benchmark harness.

Every track pairs a *degraded* input with a *clean* reference. The reference is
never synthesised: it is the original recording. What varies is how the input is
degraded, and each degradation is seeded per file (``rng(seed + file_index)``) so
a given file gets the same corruption on every run and across engines — the whole
point of a scoreboard is that every engine sees the identical input.

Datasets stream from HuggingFace, pinned to a fixed revision so the gold set does
not drift under us. Nothing large is materialised: rows arrive one at a time and
only the requested ``--limit`` are ever pulled.

Tracks
------
denoise
    `VoiceBank-DEMAND <https://huggingface.co/datasets/JacobLinCool/VoiceBank-DEMAND-16k>`_
    test set — 824 paired ``(noisy, clean)`` files at 16 kHz. The degradation is
    real recorded noise, so nothing is added here.
sr
    `VCTK <https://huggingface.co/datasets/sanchit-gandhi/vctk>`_ clean speech at
    48 kHz, downsampled to a narrowband input rate (8 or 16 kHz). The clean 48 kHz
    signal is the reference; the task is to reconstruct the missing high band.
enhance
    VCTK clean speech with a seeded *compound* degradation — additive colored
    noise at a target SNR, a synthetic exponential-decay reverb, and a lowpass —
    stacked to mimic a damaged recording. The clean 48 kHz signal is the reference.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np

from audiosronnx._kaiser import kaiser_resample

from .clips import SETS, Clip, ClipSet, _extract_audio
from .mix import degrade, peak_norm


def _stream(clip_set: ClipSet):
    """The split as a stream, with the audio left undecoded."""
    from datasets import Audio, load_dataset

    ds = load_dataset(clip_set.dataset, split=clip_set.split, streaming=True, revision=clip_set.revision)
    for column in clip_set.columns:
        ds = ds.cast_column(column, Audio(decode=False))
    return ds


@dataclass
class Sample:
    """One benchmark item: a degraded input and its clean reference."""

    id: str
    degraded: np.ndarray  # mono float32
    degraded_sr: int
    ref: Optional[np.ndarray]  # mono float32, or None for a no-reference-only item
    ref_sr: Optional[int]


# --------------------------------------------------------------------------- #
# Track iterators
# --------------------------------------------------------------------------- #
def denoise_samples(limit: int, seed: int) -> Iterator[Sample]:
    """VoiceBank+DEMAND test set: recorded noisy input, clean reference (16 kHz)."""
    for i, row in enumerate(_stream(SETS["voicebank"])):
        if i >= limit:
            break
        noisy, nsr = _extract_audio(row["noisy"])
        clean, csr = _extract_audio(row["clean"])
        yield Sample(str(row.get("id", i)), noisy, nsr, clean, csr)


def sr_samples(limit: int, seed: int, input_rate: int) -> Iterator[Sample]:
    """VCTK 48 kHz clean, downsampled to ``input_rate``."""
    for i, row in enumerate(_stream(SETS["vctk"])):
        if i >= limit:
            break
        clean, sr = _extract_audio(row["audio"])
        clean = peak_norm(clean)
        uid = f"{row.get('speaker_id', 'spk')}_{row.get('text_id', i)}"
        yield Sample(uid, kaiser_resample(clean, sr, input_rate), input_rate, clean, sr)


def enhance_samples(limit: int, seed: int) -> Iterator[Sample]:
    """VCTK 48 kHz clean under the ``restore`` condition."""
    for i, row in enumerate(_stream(SETS["vctk"])):
        if i >= limit:
            break
        clean, sr = _extract_audio(row["audio"])
        uid = f"{row.get('speaker_id', 'spk')}_{row.get('text_id', i)}"
        degraded, rate, (ref,) = degrade("restore", Clip(i, uid, sr, clean), seed)
        yield Sample(uid, degraded, rate, ref, sr)


def iter_samples(kind: str, limit: int, seed: int, input_rate: int) -> Iterator[Sample]:
    """Dispatch to the per-track iterator."""
    if kind == "denoise":
        return denoise_samples(limit, seed)
    if kind == "sr":
        return sr_samples(limit, seed, input_rate)
    if kind == "enhance":
        return enhance_samples(limit, seed)
    raise ValueError(f"unknown track kind {kind!r}")


def _provenance(name: str) -> dict:
    return {"dataset": SETS[name].dataset, "revision": SETS[name].revision, "split": SETS[name].split}


#: Provenance recorded into every summary so a table can never lose its source.
DATASET_PROVENANCE = {
    "denoise": _provenance("voicebank"),
    "sr": _provenance("vctk"),
    "enhance": {**_provenance("vctk"),
                "degradation": "seeded colored-noise + synthetic reverb + 4 kHz lowpass"},
}
