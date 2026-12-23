"""The metrics of each condition, from ``speechonnxmetrics``. It runs in its own process.

Every metric gives a score or a reason: a metric that fails, or gives a value that is not
finite, has ``None`` in ``scores`` and its message in ``errors``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import permutations
from typing import Optional

import numpy as np

from audiosronnx._kaiser import kaiser_resample

#: score keys of a metric that gives more than the one with its own name
_KEYS = {"dnsmos": ("dnsmos.ovrl", "dnsmos.sig", "dnsmos.bak"), "sigmos": ("sigmos.ovrl",)}


@dataclass(frozen=True)
class Plan:
    alone: tuple[str, ...]  # scored on the output alone
    against: tuple[str, ...]  # scored against the clean reference
    rate: int  # sample rate of both kinds of scoring


PLANS = {
    "denoise": Plan(("dnsmos",), ("si_sdr", "stoi", "estoi"), 16000),
    "sr": Plan(("sigmos",), ("lsd", "mel_l1"), 48000),
    "restore": Plan(("sigmos", "dnsmos"), ("estoi", "mcd"), 16000),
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


def _separation(outputs, out_sr, refs, ref_sr, mixture, mixture_sr) -> tuple[dict, dict]:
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
        return scores, {"si_sdri": str(exc), "estoi": str(exc)}
    try:
        scores["estoi"] = float(np.mean([against(outputs[i], refs[j], "estoi") for j, i in enumerate(order)]))
    except ValueError as exc:
        errors["estoi"] = str(exc)
    return scores, errors


def score(condition: str, outputs: list[np.ndarray], out_sr: int, refs: list[np.ndarray], ref_sr: int,
          mixture: np.ndarray, mixture_sr: int) -> tuple[dict, dict]:
    """``(scores, errors)`` of one output; ``mixture`` is what the engine got."""
    name = _plan(condition)
    if name == "separate":
        return _separation(outputs, out_sr, refs, ref_sr, mixture, mixture_sr)
    plan = PLANS[name]
    output, ref = outputs[0], refs[0]
    scores, errors = _metrics(_at(output, out_sr, plan.rate), plan.alone, plan.rate)
    out_r, ref_r = _at(output, out_sr, plan.rate), _at(ref, ref_sr, plan.rate)
    n = min(len(out_r), len(ref_r))
    more_scores, more_errors = _metrics(out_r[:n], plan.against, plan.rate, ref_r[:n])
    scores.update(more_scores)
    errors.update(more_errors)
    try:
        from speechonnxmetrics.speaker import speaker_similarity

        scores["speaker_similarity"] = float(speaker_similarity(output, out_sr, ref=ref, ref_sr=ref_sr))
    except Exception as exc:  # noqa: BLE001 - recorded, not hidden
        scores["speaker_similarity"] = None
        errors["speaker_similarity"] = f"{type(exc).__name__}: {exc}"[:200]
    return scores, errors
