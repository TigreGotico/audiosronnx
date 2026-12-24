"""Mute the parts of a recording where only another voice than the main speaker talks."""
from __future__ import annotations

from typing import Any

import numpy as np

from audiosronnx.audio import to_float32_mono


def mute_other_voices(
    audio: np.ndarray,
    rate: int,
    diarizer: Any = None,
    *,
    main_threshold: float = 0.5,
    other_threshold: float = 0.3,
    join_gap: float = 0.3,
    min_piece: float = 0.5,
    trim: float = 0.1,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Silence the pieces of ``audio`` where only another voice talks.

    ``audio`` is an array ``[samples]`` or ``[samples, channels]`` at ``rate``. ``diarizer``
    is any object with ``activity(array, sample_rate=...)`` that returns
    ``(probabilities [frames, voices], frame seconds)``. The default is
    ``speakeronnx.load_diarizer()``, which needs the ``speaker`` extra.

    The main speaker is the voice with the most frames at ``main_threshold`` or more. A
    frame is a candidate when the main speaker is under ``main_threshold`` and another
    voice is at ``other_threshold`` or more. Then, in this order: pieces with a gap under
    ``join_gap`` seconds are joined, pieces under ``min_piece`` seconds are dropped, and
    each piece loses ``trim`` seconds at each end. When no voice reaches
    ``main_threshold``, there is no main speaker and nothing is muted.

    Returns ``(copy of audio, muted intervals in seconds)``. The copy has the dtype, shape
    and rate of the input, and differs from it only inside the intervals.
    """
    mono = to_float32_mono(audio)
    out = np.array(audio)
    if mono.size == 0:
        return out, []
    if diarizer is None:
        diarizer = _default_diarizer()
    activity, frame_seconds = diarizer.activity(mono, sample_rate=rate)

    main_on = activity >= main_threshold
    if not main_on.any():
        return out, []
    main = int(main_on.sum(axis=0).argmax())
    other_on = np.delete(activity, main, axis=1) >= other_threshold
    candidate = ~main_on[:, main] & other_on.any(axis=1)

    silence = 128 if out.dtype == np.uint8 else 0
    intervals = []
    for start, end in _pieces(candidate, frame_seconds, mono.size / rate, join_gap, min_piece):
        first, last = round((start + trim) * rate), round((end - trim) * rate)
        if last > first:
            out[first:last] = silence
            intervals.append((first / rate, last / rate))
    return out, intervals


def _pieces(candidate: np.ndarray, frame_seconds: float, duration: float,
            join_gap: float, min_piece: float) -> list[tuple[float, float]]:
    """Runs of True as (start, end) in seconds, joined over short gaps, short ones dropped."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], candidate, [False]])))
    joined: list[list[float]] = []
    for first, last in zip(edges[::2], edges[1::2]):
        # The last frame can cover less than frame_seconds of audio.
        start, end = first * frame_seconds, min(last * frame_seconds, duration)
        # 1e-9 keeps a gap or a piece of exactly the limit on the right side of it.
        if joined and start - joined[-1][1] < join_gap - 1e-9:
            joined[-1][1] = end
        else:
            joined.append([start, end])
    return [(start, end) for start, end in joined if end - start >= min_piece - 1e-9]


def _default_diarizer() -> Any:
    try:
        from speakeronnx import load_diarizer
    except ImportError as exc:
        raise ImportError(
            "muting the other voices needs the 'speaker' extra: "
            "pip install 'audiosronnx[speaker]'"
        ) from exc
    return load_diarizer()
