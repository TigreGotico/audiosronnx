"""The metrics of each condition, from ``speechonnxmetrics``. It runs in its own process.

Every metric gives a score or a reason: a metric that fails, or gives a value that is not
finite, has ``None`` in ``scores`` and its message in ``errors``. An output whose length is
off the reference by more than the larger of 1 % and 50 ms has no score at all.

The output is not moved in time. Its delay against the reference, the correlation that gives
the delay and the difference in length are stored.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import permutations
from typing import Optional

import numpy as np

from audiosronnx._kaiser import kaiser_resample

#: score keys of a metric that gives more than the one with its own name
_KEYS = {"dnsmos": ("dnsmos.ovrl", "dnsmos.sig", "dnsmos.bak"),
         "sigmos": tuple(f"sigmos.{d}" for d in ("ovrl", "sig", "noise", "col", "disc", "loud", "reverb"))}
#: these grow with a difference of level, so the output gets the RMS of the reference first
_LEVEL_MATCHED = ("lsd", "mel_l1")


@dataclass(frozen=True)
class Plan:
    alone: tuple[str, ...]  # scored on the output alone, at its own rate
    against: tuple[str, ...]  # scored against the clean reference
    rate: int  # sample rate of the scoring against the reference


PLANS = {
    "denoise": Plan(("dnsmos", "dnsmos_p808"), ("si_sdr", "stoi", "estoi"), 16000),
    "sr": Plan(("sigmos",), ("lsd", "mel_l1"), 48000),
    "restore": Plan(("sigmos", "dnsmos", "dnsmos_p808"), ("estoi", "stoi", "mcd", "log_f0_rmse"), 16000),
}


def _plan(condition: str) -> str:
    if condition.startswith("sr"):
        return "sr"
    return {"restore": "restore", "sep0db": "separate"}.get(condition, "denoise")


def keys(condition: str) -> list[str]:
    """Every score key of a condition."""
    name = _plan(condition)
    if name == "separate":
        return ["si_sdri", "estoi"]
    plan = PLANS[name]
    metric_keys = [k for metric in (*plan.alone, *plan.against) for k in _KEYS.get(metric, (metric,))]
    return [*metric_keys, "speaker_similarity"]


def _at(x: np.ndarray, sr: int, rate: int) -> np.ndarray:
    return x if sr == rate else kaiser_resample(x, sr, rate)


def _metrics(audio: np.ndarray, names, sr: int, ref: Optional[np.ndarray] = None) -> tuple[dict, dict]:
    import speechonnxmetrics as sm

    row = sm.score_batch([audio], list(names), refs=None if ref is None else [ref], sr=sr)[0]
    scores, errors = {}, {}
    for name in names:
        failure = row.get("_errors", {}).get(name)
        for key in _KEYS.get(name, (name,)):
            if failure is None and math.isfinite(row[key]):
                scores[key] = float(row[key])
            else:
                scores[key] = None
                errors[key] = str(failure or "the value is not finite")[:200]
    return scores, errors


#: what ``score`` measures beside the scores; all None for a clip with no output
NO_FACTS = dict.fromkeys(("delay_ms", "correlation", "length_ms"))


def _length_error(audio: np.ndarray, sr: int, ref: np.ndarray, ref_sr: int) -> Optional[str]:
    got, want = len(audio) / sr, len(ref) / ref_sr
    if abs(got - want) > max(0.01 * want, 0.05):
        return f"length: the output holds {got:.3f} s and the reference {want:.3f} s"
    return None


def _delay_ms(output: np.ndarray, ref: np.ndarray, rate: int) -> tuple[Optional[float], Optional[float]]:
    """The lag of the strongest cross-correlation, up to 500 ms, positive when the output is
    late; and that correlation, normalised to 1 for a copy."""
    if not output.any() or not ref.any():
        return None, None
    size = 1 << (len(output) + len(ref)).bit_length()
    correlation = np.fft.irfft(np.fft.rfft(output, size) * np.conj(np.fft.rfft(ref, size)), size)
    reach = min(rate // 2, len(output) - 1, len(ref) - 1)
    lags = np.arange(-reach, reach + 1)
    lag = lags[np.argmax(np.abs(correlation[lags]))]
    peak = abs(float(correlation[lag])) / float(np.linalg.norm(output) * np.linalg.norm(ref))
    return round(float(lag) * 1000 / rate, 3), round(peak, 3)


def _separation(outputs, out_sr, refs, ref_sr, mixture, mixture_sr) -> tuple[dict, dict, dict]:
    """SI-SDR improvement over the mixture and ESTOI, for the best order of the outputs."""
    rate = 16000
    refs = [_at(r, ref_sr, rate) for r in refs]
    mixture = _at(mixture, mixture_sr, rate)
    outputs = [_at(o, out_sr, rate) for o in outputs]

    def against(audio, ref, metric):
        n = min(len(audio), len(ref))
        scores, errors = _metrics(audio[:n], [metric], rate, ref[:n])
        if errors:
            raise ValueError(errors[metric])
        return scores[metric]

    scores, errors = {"si_sdri": None, "estoi": None}, {}
    try:
        table = [[against(o, r, "si_sdr") for r in refs] for o in outputs]
        order = max(permutations(range(len(outputs)), len(refs)),
                    key=lambda p: sum(table[i][j] for j, i in enumerate(p)))
        gains = [table[i][j] - against(mixture, refs[j], "si_sdr") for j, i in enumerate(order)]
        scores["si_sdri"] = float(np.mean(gains))
    except ValueError as exc:
        return scores, {"si_sdri": str(exc), "estoi": str(exc)}, {}
    try:
        scores["estoi"] = float(np.mean([against(outputs[i], refs[j], "estoi") for j, i in enumerate(order)]))
    except ValueError as exc:
        errors["estoi"] = str(exc)
    found = [_delay_ms(outputs[i], refs[j], rate) for j, i in enumerate(order)]
    found = [pair for pair in found if pair[0] is not None]
    if not found:
        return scores, errors, {}
    delay, correlation = np.median(found, axis=0)
    return scores, errors, {"delay_ms": float(delay), "correlation": float(correlation)}


def score(condition: str, outputs: list[np.ndarray], out_sr: int, refs: list[np.ndarray], ref_sr: int,
          mixture: np.ndarray, mixture_sr: int) -> tuple[dict, dict, dict]:
    """``(scores, errors, facts)`` of one output; ``mixture`` is what the engine got."""
    length_ms = round(1000 * max((len(o) / out_sr - len(refs[0]) / ref_sr for o in outputs), key=abs), 3)
    facts = {**NO_FACTS, "length_ms": length_ms}
    for output in outputs:
        reason = _length_error(output, out_sr, refs[0], ref_sr)
        if reason:
            return dict.fromkeys(keys(condition)), dict.fromkeys(keys(condition), reason), facts
    name = _plan(condition)
    if name == "separate":
        scores, errors, found = _separation(outputs, out_sr, refs, ref_sr, mixture, mixture_sr)
        return scores, errors, {**facts, **found}
    plan = PLANS[name]
    output, ref = outputs[0], refs[0]
    scores, errors = {}, {}

    def add(audio, names, rate, reference=None):
        more_scores, more_errors = _metrics(audio, names, rate, reference)
        scores.update(more_scores)
        errors.update(more_errors)

    for metric in plan.alone:
        add(output, [metric], out_sr)  # each model resamples in its own way
    out_r, ref_r = _at(output, out_sr, plan.rate), _at(ref, ref_sr, plan.rate)
    n = min(len(out_r), len(ref_r))
    out_r, ref_r = out_r[:n], ref_r[:n]
    power = float(np.mean(out_r ** 2))
    level = out_r * math.sqrt(float(np.mean(ref_r ** 2)) / power) if power else out_r
    for metric in plan.against:
        add(level if metric in _LEVEL_MATCHED else out_r, [metric], plan.rate, ref_r)
    try:
        from speechonnxmetrics.speaker import speaker_similarity

        scores["speaker_similarity"] = float(speaker_similarity(output, out_sr, ref=ref, ref_sr=ref_sr))
    except Exception as exc:  # noqa: BLE001 - recorded, not hidden
        scores["speaker_similarity"] = None
        errors["speaker_similarity"] = f"{type(exc).__name__}: {exc}"[:200]
    facts["delay_ms"], facts["correlation"] = _delay_ms(_at(output, out_sr, ref_sr), ref, ref_sr)
    return scores, errors, facts
