"""The conditions of the board: what each engine gets, and what its output is compared to.

Every condition is a function of the clip, its position in the manifest and the seed, so
two engines get the same input.

SNR is over the whole clip, not over active speech. The noise of the ``snr*`` conditions
is the clip's own VoiceBank residual (noisy minus clean), scaled to the SNR.

``sr8k`` and ``sr16k`` use the resampler of the package. It is at about -15 dB just above
the new Nyquist frequency, and at -26 dB at 250 Hz above it for sr8k and at 500 Hz above it
for sr16k, so a little energy folds back.
"""
from __future__ import annotations

import math

import numpy as np

from audiosronnx._kaiser import kaiser_resample

#: condition name to the clip set that it reads
CONDITIONS = {
    "noisy": "voicebank",  # as published
    "snr0": "voicebank",
    "snr5": "voicebank",
    "snr10": "voicebank",
    "snr20": "voicebank",
    "clean": "voicebank",  # no noise: what does the engine damage?
    "sr8k": "vctk",
    "sr16k": "vctk",
    "restore": "vctk",  # noise, reverb and a 4 kHz lowpass
    "sep0db": "vctk_pairs",  # two speakers at equal power
}


#: direct-to-reverberant ratio of the synthetic rooms, in dB
DRR_DB = (0.0, 10.0)


def colored_noise(rng: np.random.Generator, n: int, exponent: float = 1.0) -> np.ndarray:
    """1/f**exponent noise with unit variance."""
    spec = np.fft.rfft(rng.standard_normal(n).astype(np.float32))
    freqs = np.fft.rfftfreq(n)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.power(freqs[1:], exponent / 2.0)
    shaped = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    return shaped / (float(shaped.std()) or 1.0)


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    clean_p = float((clean ** 2).mean())
    noise_p = float((noise ** 2).mean())  # the manifest refuses a silent residual
    gain = math.sqrt(clean_p / (noise_p * (10.0 ** (snr_db / 10.0))))
    return (clean + gain * noise).astype(np.float32)


def synthetic_reverb(rng: np.random.Generator, x: np.ndarray, sr: int, rt60: float = 0.4) -> np.ndarray:
    """Convolve with a synthetic room: a direct path of gain 1 and a decaying noise tail.
    The direct-to-reverberant energy ratio comes from ``rng``, within ``DRR_DB``."""
    length = int(rt60 * sr)
    t = np.arange(length, dtype=np.float32) / sr
    ir = rng.standard_normal(length).astype(np.float32) * np.exp(-6.9 * t / rt60)
    ir[0] = 0.0
    drr = rng.uniform(*DRR_DB)
    ir *= math.sqrt(10.0 ** (-drr / 10.0) / float((ir ** 2).sum()))
    ir[0] = 1.0
    return np.convolve(x, ir)[: x.shape[0]].astype(np.float32)


def lowpass(x: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    """Brick-wall lowpass."""
    spec = np.fft.rfft(x)
    spec[np.fft.rfftfreq(x.shape[0], d=1.0 / sr) > cutoff_hz] = 0.0
    return np.fft.irfft(spec, n=x.shape[0]).astype(np.float32)


def peak_norm(x: np.ndarray, peak: float = 0.95) -> np.ndarray:
    return (x * (peak / (float(np.abs(x).max()) or 1.0))).astype(np.float32)


def _fit(signals: list[np.ndarray]) -> list[np.ndarray]:
    """Scale all signals by one gain when a peak passes full scale, so ratios stay."""
    top = max(float(np.abs(s).max()) for s in signals)
    return [s / top for s in signals] if top > 1.0 else signals


def degrade(condition: str, clip, seed: int) -> tuple[np.ndarray, int, list[np.ndarray]]:
    """``(input, input_rate, references)`` of one clip. The references are at ``clip.sr``.

    Only ``sep0db`` has two references, one for each speaker.
    """
    clean, sr = clip.clean, clip.sr
    if condition == "noisy":
        return clip.noisy, sr, [clean]
    if condition == "clean":
        return clean, sr, [clean]
    if condition.startswith("snr"):
        mixed = mix_at_snr(clean, clip.noisy - clean, float(condition[3:]))
        mixed, ref = _fit([mixed, clean])
        return mixed, sr, [ref]
    if condition in ("sr8k", "sr16k"):
        ref = peak_norm(clean)
        rate = 8000 if condition == "sr8k" else 16000
        return kaiser_resample(ref, sr, rate), rate, [ref]
    if condition == "restore":
        ref = peak_norm(clean)
        rng = np.random.default_rng(seed + clip.position)
        wet = synthetic_reverb(rng, ref, sr, rt60=0.35)
        noisy = mix_at_snr(wet, colored_noise(rng, wet.shape[0]), 5.0 if clip.position % 2 else 15.0)
        return peak_norm(lowpass(noisy, sr, cutoff_hz=4000.0)), sr, [ref]
    if condition == "sep0db":
        n = min(clean.shape[0], clip.second.shape[0])
        first, second = clean[:n], clip.second[:n]
        second = second * math.sqrt(float((first ** 2).mean()) / (float((second ** 2).mean()) + 1e-12))
        mixed, first, second = _fit([first + second, first, second])
        return mixed, sr, [first, second]
    raise ValueError(f"unknown condition {condition!r}; choose from {', '.join(CONDITIONS)}")
