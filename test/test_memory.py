"""Peak memory of the steps whose size grows with the clip or with the pair of rates."""
from __future__ import annotations

import tracemalloc

import numpy as np
import soundfile  # noqa: F401  (its import must not count towards a peak)

from audiosronnx import _kaiser
from audiosronnx._kaiser import kaiser_resample
from audiosronnx.audio import write_wav

MiB = 2**20


def _peak(call) -> int:
    tracemalloc.start()
    try:
        call()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_write_wav_holds_no_float64_copy_of_the_clip(tmp_path):
    x = np.zeros(48000 * 60, np.float32)  # 11 MiB; its 16-bit form is 5.5 MiB
    assert _peak(lambda: write_wav(str(tmp_path / "a.wav"), x, 48000)) < 16 * MiB


def test_a_coprime_pair_resamples_without_float64_arrays_of_the_whole_grid():
    # 3200 phases of 1635 taps: 20 MiB as float32, 40 MiB for each float64 array
    x = np.zeros(1601, np.float32)
    assert _peak(lambda: kaiser_resample(x, 1601, 3200)) < 80 * MiB


def test_the_size_of_a_kernel_block_does_not_change_the_output(monkeypatch):
    x = np.random.default_rng(0).uniform(-1, 1, 2001).astype(np.float32)
    whole = kaiser_resample(x, 2001, 3200)
    monkeypatch.setattr(_kaiser, "_BLOCK", 1)  # one phase at a time
    assert np.array_equal(kaiser_resample(x, 2001, 3200), whole)
