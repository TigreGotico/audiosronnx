"""Peak memory of the steps whose size grows with the clip or with the pair of rates."""
from __future__ import annotations

import tracemalloc

import numpy as np
import pytest
import soundfile  # noqa: F401  (its import must not count towards a peak)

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


@pytest.mark.xfail(strict=True, reason="the clip is converted through a float64 copy")
def test_write_wav_holds_no_float64_copy_of_the_clip(tmp_path):
    x = np.zeros(48000 * 60, np.float32)  # 11 MiB; its 16-bit form is 5.5 MiB
    assert _peak(lambda: write_wav(str(tmp_path / "a.wav"), x, 48000)) < 16 * MiB


@pytest.mark.xfail(strict=True, reason="the kernel is built from float64 arrays of the whole grid")
def test_a_coprime_pair_resamples_without_float64_arrays_of_the_whole_grid():
    # 3200 phases of 1635 taps: 20 MiB as float32, 40 MiB for each float64 array
    x = np.zeros(1601, np.float32)
    assert _peak(lambda: kaiser_resample(x, 1601, 3200)) < 80 * MiB
