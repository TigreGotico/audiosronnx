"""Peak memory of the steps whose size grows with the clip or with the pair of rates."""
from __future__ import annotations

import tracemalloc

import numpy as np
import pytest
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


@pytest.mark.xfail(strict=True, reason="the kernel of all phases exists at once")
@pytest.mark.parametrize("orig_sr, new_sr", [(1601, 3200), (8001, 16000)])
def test_a_coprime_pair_resamples_without_the_kernel_of_all_phases(orig_sr, new_sr):
    # as float32 that kernel is 20 MiB for 1601 Hz and 490 MiB for 8001 Hz
    x = np.zeros(orig_sr, np.float32)
    assert _peak(lambda: kaiser_resample(x, orig_sr, new_sr)) < 24 * MiB


def test_the_size_of_a_kernel_block_does_not_change_the_output(monkeypatch):
    x = np.random.default_rng(0).uniform(-1, 1, 2001).astype(np.float32)
    whole = kaiser_resample(x, 2001, 3200)
    monkeypatch.setattr(_kaiser, "_BLOCK", 1)  # one phase at a time
    assert np.array_equal(kaiser_resample(x, 2001, 3200), whole)
