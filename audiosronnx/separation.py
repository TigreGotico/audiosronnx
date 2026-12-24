"""Helpers for separated sources: permutation alignment and the main-voice pick."""
from __future__ import annotations

import itertools
from typing import List, Optional, Sequence, Union

import numpy as np

from audiosronnx.audio import load_audio, resample

_FRAME_MS = 20
#: A frame counts as voiced when its RMS is within 20 dB of the loudest frame.
_VOICED_RATIO = 0.1


def best_permutation(reference: np.ndarray, current: np.ndarray) -> List[int]:
    """Order of ``current`` rows that best matches ``reference`` rows.

    Both arrays are ``[sources, samples]`` over the same span. The score of an order is
    the sum of the normalised correlations of the matched rows. The identity order wins
    ties, so silent overlaps never reorder anything.
    """
    n = reference.shape[0]
    ref = reference - reference.mean(axis=1, keepdims=True)
    cur = current - current.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(ref, axis=1)[:, None] * np.linalg.norm(cur, axis=1)[None, :]
    corr = (ref @ cur.T) / np.where(norms > 1e-12, norms, 1.0)
    best, best_score = list(range(n)), corr.trace()
    for order in itertools.permutations(range(n)):
        score = sum(corr[i, order[i]] for i in range(n))
        if score > best_score + 1e-9:
            best, best_score = list(order), score
    return best


def _frame_rms(x: np.ndarray, rate: int) -> np.ndarray:
    frame = max(1, rate * _FRAME_MS // 1000)
    n = x.size // frame
    if n == 0:
        return np.array([np.sqrt(np.mean(x ** 2))]) if x.size else np.zeros(1)
    return np.sqrt((x[:n * frame].reshape(n, frame) ** 2).mean(axis=1))


def voiced_energy(x: np.ndarray, rate: int, floor: float) -> float:
    """Summed energy of the 20 ms frames whose RMS is at least ``floor``."""
    rms = _frame_rms(np.asarray(x, dtype=np.float64), rate)
    return float((rms[rms >= floor] ** 2).sum())


def _embed(embedder, audio: np.ndarray, rate: int) -> np.ndarray:
    target = embedder.sample_rate
    return embedder.embed(
        resample(np.asarray(audio, dtype=np.float32), rate, target), sample_rate=target)


def main_voice(
    sources: Sequence[np.ndarray],
    rate: int,
    enrollment: Optional[Union[str, np.ndarray]] = None,
    embedder: Union[str, object] = "titanet-large",
) -> np.ndarray:
    """Pick the source that carries the main speaker.

    With ``enrollment`` (a path, or an array at ``rate``) the pick is the source whose
    speaker vector has the highest cosine to the enrollment vector. ``embedder`` is a
    ``speakeronnx`` model alias, or any object with ``embed(array, sample_rate=...)`` and
    ``sample_rate``. The array it gets is already at its ``sample_rate``.
    That path needs the ``speaker`` extra.

    Without ``enrollment`` the pick is the source with the most voiced energy. A frame is
    voiced when its RMS is within 20 dB of the loudest frame of any source. No model runs.
    """
    if not sources:
        raise ValueError("main_voice needs at least one source")
    if enrollment is None:
        peak = max(float(_frame_rms(np.asarray(s, dtype=np.float64), rate).max()) for s in sources)
        energies = [voiced_energy(s, rate, _VOICED_RATIO * peak) for s in sources]
        return sources[int(np.argmax(energies))]

    if isinstance(embedder, str):
        try:
            from speakeronnx import SpeakerEmbedder
        except ImportError as exc:
            raise ImportError(
                "picking the main voice by speaker vector needs the 'speaker' extra: "
                "pip install 'audiosronnx[speaker]'"
            ) from exc
        embedder = SpeakerEmbedder(model=embedder)

    enrolled, enrolled_rate = (
        load_audio(enrollment) if isinstance(enrollment, str) else (enrollment, rate)
    )
    reference = _embed(embedder, enrolled, enrolled_rate)
    scores = [_cosine(reference, _embed(embedder, s, rate)) for s in sources]
    return sources[int(np.argmax(scores))]


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a.ravel(), b.ravel()) / denom) if denom > 0 else 0.0
