import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "conversion"))
from _parity import compare, passes, si_sdr  # noqa: E402


def test_si_sdr_of_known_noise_level():
    rng = np.random.default_rng(0)
    ref = rng.standard_normal(100_000)
    noise = rng.standard_normal(100_000)
    noise -= (noise @ ref) / (ref @ ref) * ref      # orthogonal to ref
    noise *= 1e-3 / np.sqrt(np.mean(noise ** 2))    # 60 dB below the unit-RMS ref
    assert abs(si_sdr(ref, 2.0 * (ref + noise)) - 60.0) < 0.1


def test_compare_reports_error_relative_to_peak():
    ref = np.zeros((1, 2, 1000))
    ref[0, 0, 10] = 20.0
    ref[0, 1, 10] = 5.0
    got = ref.copy()
    got[0, 1, 20] = 1e-3
    m = compare(ref, got)
    assert m["max_abs"] == 1e-3
    assert m["rel_peak"] == 1e-3 / 5.0
    assert m["ref_peak"] == 5.0


def test_passes_needs_both_limits():
    m = {"rel_peak": 5e-5, "si_sdr_db": 59.0}
    assert not passes(m, 1e-4, 60.0)
    assert passes({**m, "si_sdr_db": 61.0}, 1e-4, 60.0)
    assert not passes({**m, "rel_peak": 2e-4, "si_sdr_db": 61.0}, 1e-4, 60.0)
