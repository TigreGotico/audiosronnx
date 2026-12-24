"""mute_other_voices: the rules on a fixed activity array, and one run of the real diarizer."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

from audiosronnx import mute_other_voices
from audiosronnx.audio import read_wav

RATE = 16000
FRAME = 0.08
HOP = 1280                                          # samples in one 80 ms frame
TRIM = 1600                                         # samples in 0.1 s
TWO_VOICES = os.path.join(os.path.dirname(__file__), "resources", "two_voices.flac")
SECOND_VOICE = (93680 / RATE, 171040 / RATE)        # speaker B in two_voices.flac, seconds


class _Diarizer:
    """Returns a fixed activity array and records what it was given."""

    def __init__(self, activity):
        self._activity = np.asarray(activity, dtype=np.float32)

    def activity(self, audio, sample_rate=None):
        self.audio, self.sample_rate = audio, sample_rate
        return self._activity, FRAME


def _activity(*runs, voices=4):
    """Rows from ``(frames, {voice: probability})`` runs."""
    rows = []
    for frames, probs in runs:
        row = [probs.get(v, 0.0) for v in range(voices)]
        rows += [row] * frames
    return np.array(rows, dtype=np.float32)


MAIN = {0: 0.9}
OTHER = {1: 0.9}
NOBODY: dict = {}


def _noise(n, seed=0):
    return (0.3 * np.random.RandomState(seed).randn(n)).astype(np.float32)


def _run(activity, audio=None, **kw):
    audio = _noise(len(activity) * HOP) if audio is None else audio
    out, intervals = mute_other_voices(audio, RATE, _Diarizer(activity), **kw)
    return audio, out, [(round(a * RATE), round(b * RATE)) for a, b in intervals]


# --------------------------------------------------------------------------- #
# The rules
# --------------------------------------------------------------------------- #
def test_only_the_trimmed_piece_is_zero_and_the_rest_is_bit_equal():
    audio, out, pieces = _run(_activity((50, MAIN), (10, OTHER), (20, MAIN)))
    first, last = 50 * HOP + TRIM, 60 * HOP - TRIM
    assert pieces == [(first, last)]
    expected = audio.copy()
    expected[first:last] = 0
    np.testing.assert_array_equal(out, expected)
    assert audio[first:last].all()                  # the caller's array is not changed


def test_main_speaker_is_the_voice_with_the_most_frames():
    """Voice 2 has more frames; voice 0 is louder in probability but shorter."""
    _, _, pieces = _run(_activity((10, {0: 1.0}), (30, {2: 0.6})))
    assert pieces == [(0 + TRIM, 10 * HOP - TRIM)]


def test_main_speaker_count_uses_the_main_threshold():
    activity = _activity((20, {0: 0.9}), (30, {1: 0.49}))
    assert _run(activity)[2] == [(20 * HOP + TRIM, 50 * HOP - TRIM)]
    assert _run(activity, main_threshold=0.4)[2] == [(0 + TRIM, 20 * HOP - TRIM)]


@pytest.mark.parametrize("main, other, muted", [
    (0.25, 0.3125, True),
    (0.25, 0.25, False),                            # the other voice is under 0.3
    (0.5, 0.9, False),                              # overlap: the main speaker is at 0.5
    (0.4375, 0.9, True),
])
def test_threshold_edges(main, other, muted):
    _, _, pieces = _run(_activity((50, MAIN), (10, {0: main, 1: other})))
    assert bool(pieces) is muted


def test_other_threshold_is_inclusive():
    activity = _activity((50, MAIN), (10, {1: 0.25}))
    assert _run(activity, other_threshold=0.25)[2]


def test_gap_under_the_limit_is_joined():
    """3 frames are 0.24 s, 4 frames are 0.32 s."""
    joined = _run(_activity((50, MAIN), (10, OTHER), (3, NOBODY), (10, OTHER)))[2]
    assert joined == [(50 * HOP + TRIM, 73 * HOP - TRIM)]
    apart = _run(_activity((50, MAIN), (10, OTHER), (4, NOBODY), (10, OTHER)))[2]
    assert apart == [(50 * HOP + TRIM, 60 * HOP - TRIM), (64 * HOP + TRIM, 74 * HOP - TRIM)]


def test_short_piece_is_dropped():
    """6 frames are 0.48 s, 7 frames are 0.56 s."""
    assert _run(_activity((50, MAIN), (6, OTHER), (5, MAIN)))[2] == []
    assert len(_run(_activity((50, MAIN), (7, OTHER), (5, MAIN)))[2]) == 1


def test_join_runs_before_drop_and_drop_before_trim():
    """Two 0.4 s pieces survive once joined; 0.56 s survives although 0.36 s is left."""
    assert len(_run(_activity((50, MAIN), (5, OTHER), (2, NOBODY), (5, OTHER)))[2]) == 1
    (first, last), = _run(_activity((50, MAIN), (7, OTHER), (5, MAIN)))[2]
    assert last - first == 7 * HOP - 2 * TRIM


def test_limits_that_are_a_multiple_of_the_frame():
    """A gap of exactly join_gap stays open and a piece of exactly min_piece stays."""
    activity = _activity((50, MAIN), (3, OTHER), (3, NOBODY), (3, OTHER))
    assert len(_run(activity, join_gap=3 * FRAME, min_piece=3 * FRAME, trim=0.0)[2]) == 2


def test_trim_that_eats_the_piece_mutes_nothing():
    audio, out, pieces = _run(_activity((50, MAIN), (10, OTHER)), trim=0.4)
    assert pieces == []
    np.testing.assert_array_equal(out, audio)


# --------------------------------------------------------------------------- #
# Frames to samples
# --------------------------------------------------------------------------- #
def test_piece_in_a_partial_last_frame_ends_at_the_audio_end():
    activity = _activity((50, MAIN), (10, OTHER))
    audio = _noise(59 * HOP + 300)                  # the last frame has 300 samples
    _, out, pieces = _run(activity, audio)
    assert pieces == [(50 * HOP + TRIM, audio.size - TRIM)]
    np.testing.assert_array_equal(out[-TRIM:], audio[-TRIM:])


def test_the_input_rate_is_kept():
    activity = _activity((50, MAIN), (10, OTHER), (20, MAIN))
    rate = 44100
    audio = _noise(int(len(activity) * FRAME * rate))
    diarizer = _Diarizer(activity)
    out, ((start, end),) = mute_other_voices(audio, rate, diarizer)
    assert diarizer.sample_rate == rate and out.size == audio.size
    assert (start, end) == pytest.approx((4.1, 4.7), abs=1 / rate)
    np.testing.assert_array_equal(np.flatnonzero(out == 0),
                                  np.arange(round(start * rate), round(end * rate)))


@pytest.mark.parametrize("dtype, silence", [(np.int16, 0), (np.uint8, 128)])
def test_stereo_integer_audio_keeps_its_dtype_and_shape(dtype, silence):
    activity = _activity((50, MAIN), (10, OTHER))
    audio = np.random.RandomState(1).randint(1, 100, (len(activity) * HOP, 2)).astype(dtype)
    diarizer = _Diarizer(activity)
    out, _ = mute_other_voices(audio, RATE, diarizer)
    assert diarizer.audio.ndim == 1 and diarizer.audio.dtype == np.float32
    expected = audio.copy()
    expected[50 * HOP + TRIM:60 * HOP - TRIM] = silence
    assert out.dtype == dtype
    np.testing.assert_array_equal(out, expected)


# --------------------------------------------------------------------------- #
# Nothing to mute
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("activity", [
    _activity((60, MAIN)),
    _activity((30, MAIN), (30, NOBODY)),
    _activity((60, {0: 0.4, 1: 0.4})),              # nobody reaches main_threshold
    _activity((60, {0: 0.9}), voices=1),
])
def test_no_other_voice_returns_the_input_unchanged(activity):
    audio, out, pieces = _run(activity)
    assert pieces == []
    np.testing.assert_array_equal(out, audio)


def test_empty_audio_runs_no_diarizer():
    out, intervals = mute_other_voices(np.zeros(0, dtype=np.float32), RATE, diarizer=object())
    assert out.size == 0 and intervals == []


def test_the_missing_extra_is_named(monkeypatch):
    monkeypatch.setitem(sys.modules, "speakeronnx", None)
    with pytest.raises(ImportError, match=r"audiosronnx\[speaker\]"):
        mute_other_voices(_noise(RATE), RATE)


# --------------------------------------------------------------------------- #
# The real diarizer on real speech
# --------------------------------------------------------------------------- #
def test_sortformer_mutes_the_second_voice_of_a_real_recording():
    """two_voices.flac: speaker A, then speaker B, then speaker A (docs/separation.md)."""
    speakeronnx = pytest.importorskip("speakeronnx", reason="needs the 'speaker' extra")
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        diarizer = speakeronnx.load_diarizer()
    except LocalEntryNotFoundError as exc:          # the Hub cannot be reached
        pytest.skip(f"the diarizer cannot be downloaded: {exc}")

    audio, rate = read_wav(TWO_VOICES)
    out, intervals = mute_other_voices(audio, rate, diarizer)
    b_start, b_end = SECOND_VOICE
    assert intervals
    assert all(b_start <= start and end <= b_end for start, end in intervals)
    assert sum(end - start for start, end in intervals) >= 0.6 * (b_end - b_start)
    first, last = round(b_start * rate), round(b_end * rate)
    np.testing.assert_array_equal(out[:first], audio[:first])
    np.testing.assert_array_equal(out[last:], audio[last:])
