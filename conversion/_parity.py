"""Parity metrics between a torch reference and an ONNX Runtime output (numpy only)."""
from __future__ import annotations

import numpy as np


def si_sdr(ref: np.ndarray, est: np.ndarray) -> float:
    """Scale-invariant SDR of ``est`` against ``ref`` in dB (1-D signals)."""
    ref = ref.astype(np.float64).ravel()
    est = est.astype(np.float64).ravel()
    target = (est @ ref) / max(ref @ ref, 1e-300) * ref
    noise = est - target
    return float(10 * np.log10(max(target @ target, 1e-300) / max(noise @ noise, 1e-300)))


def compare(ref: np.ndarray, got: np.ndarray) -> dict:
    """Per-signal error of ``got`` against ``ref``; both ``[..., time]``.

    ``rel_peak`` is the max abs error divided by the peak of the reference signal.
    The worst value over the signals is reported.
    """
    ref = ref.reshape(-1, ref.shape[-1]).astype(np.float64)
    got = got.reshape(-1, got.shape[-1]).astype(np.float64)
    err = np.abs(ref - got).max(axis=1)
    peak = np.abs(ref).max(axis=1)
    rms = np.sqrt(np.mean(ref ** 2, axis=1))
    return {
        "max_abs": float(err.max()),
        "ref_peak": float(peak.min()),
        "ref_rms": float(rms.min()),
        "rel_peak": float((err / np.maximum(peak, 1e-12)).max()),
        "si_sdr_db": float(np.min([si_sdr(r, g) for r, g in zip(ref, got)])),  # keeps a NaN
    }


def describe(m: dict) -> str:
    return (f"max abs err={m['max_abs']:.2e} ref peak={m['ref_peak']:.3g} "
            f"ref rms={m['ref_rms']:.3g} err/peak={m['rel_peak']:.2e} "
            f"SI-SDR={m['si_sdr_db']:.1f} dB")


def passes(m: dict, rel_peak: float, min_si_sdr_db: float) -> bool:
    return m["rel_peak"] <= rel_peak and m["si_sdr_db"] >= min_si_sdr_db
