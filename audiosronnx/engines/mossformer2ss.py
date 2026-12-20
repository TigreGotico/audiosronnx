"""MossFormer2 speech-separation adapter: ``mossformer2ss``.

ClearerVoice-Studio ``MossFormer2_SS_16K`` splits a mixture of two voices into two
signals at 16 kHz. The graph is waveform to waveform::

    mix[1, 32000]  ->  sources[1, 2, 32000]

Fixed window
------------
A graph traced with a dynamic time axis does not match torch at lengths above its trace
length. The published graph therefore takes a fixed 2 s window, the same window that
upstream decodes with. The adapter slides it with a crossfaded overlap.

Source order
------------
The model does not keep a speaker in the same output slot from one window to the next.
Before a window joins the output, its sources are matched to the output so far by their
correlation over the overlap, so each output signal follows one voice.

Levels
------
As upstream does, the input is peak-normalised before the model. Each source is then
scaled to the RMS of the input.

ONNX artifact: ``OpenVoiceOS-Model-Exports/mossformer2-ss-onnx`` (Apache-2.0).

Reference
---------
- https://github.com/modelscope/ClearerVoice-Studio  (Apache-2.0)
- https://huggingface.co/alibabasglab/MossFormer2_SS_16K
"""
from __future__ import annotations

import os
from typing import List, Optional, Union

import numpy as np

from audiosronnx._kaiser import kaiser_resample
from audiosronnx.base import EngineEntry, Separator, register_engine
from audiosronnx.resolver import resolve
from audiosronnx.separation import best_permutation, main_voice as pick_main_voice

_HF_REPO = "OpenVoiceOS-Model-Exports/mossformer2-ss-onnx"
# None until the export is uploaded: an unpinned download is refused.
_HF_REVISION: Optional[str] = None
_ONNX = "mossformer2_ss_16k.onnx"

_SR = 16000
_WINDOW = 32000               # 2 s, the length the graph was traced at
_OVERLAP = 8000               # 0.5 s crossfade, upstream's 75 % stride
_NUM_SOURCES = 2


class MossFormer2SSAdapter(Separator):
    """MossFormer2 two-speaker separation, run over a fixed 2 s window.

    Parameters
    ----------
    main_voice:
        When true, :meth:`separate` returns the one array that carries the main voice
        instead of the list of sources.
    enrollment:
        With ``main_voice``: a path or an array at 16 kHz of the speaker to keep. Without
        it, the source with the most voiced energy is kept.
    embedder:
        With ``enrollment``: a ``speakeronnx`` model alias (needs the ``speaker`` extra).
    onnx_path:
        A local graph, used instead of the Hugging Face download.
    providers, cache_dir, revision:
        onnxruntime execution providers, download cache, pinned revision.
    """

    input_sample_rate = _SR
    num_sources = _NUM_SOURCES

    def __init__(
        self,
        *,
        main_voice: bool = False,
        enrollment: Optional[Union[str, np.ndarray]] = None,
        embedder: str = "titanet-large",
        providers: Optional[List[str]] = None,
        cache_dir: Optional[str] = None,
        revision: Optional[str] = None,
        onnx_path: Optional[str] = None,
        **cfg,
    ):
        super().__init__(**cfg)
        self._main_voice = main_voice
        self._enrollment = enrollment
        self._embedder = embedder
        self._providers = providers
        self._cache_dir = cache_dir
        self._revision = revision if revision is not None else _HF_REVISION
        self._onnx_path = onnx_path
        self._sess = None

    def _ensure_models(self) -> None:
        if self._sess is not None:
            return
        if self._onnx_path is None and self._revision is None:
            raise FileNotFoundError(
                f"no published revision of {_HF_REPO} is pinned yet. Export the graph with "
                "conversion/export_mossformer2ss.py and pass onnx_path=..., or pass revision=...")
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = os.cpu_count() or 4
        path = self._onnx_path or resolve(
            _ONNX, hf_repo=_HF_REPO, revision=self._revision, cache_dir=self._cache_dir)
        self._sess = ort.InferenceSession(
            path, sess_options=opts, providers=self._providers or ["CPUExecutionProvider"])

    def _run_window(self, chunk: np.ndarray) -> np.ndarray:
        """Separate one chunk of at most ``_WINDOW`` samples; returns ``[sources, chunk]``."""
        padded = np.pad(chunk, (0, _WINDOW - chunk.size)) if chunk.size < _WINDOW else chunk
        out = self._sess.run(None, {"mix": padded[None].astype(np.float32)})[0]
        return out.reshape(_NUM_SOURCES, _WINDOW)[:, :chunk.size].astype(np.float64)

    def _separate_array(self, audio: np.ndarray, sample_rate: int) -> List[np.ndarray]:
        self._ensure_models()
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if sample_rate != _SR:
            x = np.asarray(kaiser_resample(x, sample_rate, _SR), dtype=np.float32)
        n = x.size
        peak = float(np.abs(x).max()) if n else 0.0
        if not np.isfinite(x).all() or peak == 0.0:
            return [np.zeros(n, dtype=np.float32) for _ in range(_NUM_SOURCES)]
        unit = x / peak

        stride = _WINDOW - _OVERLAP
        out = np.zeros((_NUM_SOURCES, n), dtype=np.float64)
        weight = np.zeros(n, dtype=np.float64)
        ramp = np.linspace(0.0, 1.0, _OVERLAP, dtype=np.float64)
        start = 0
        while start < n:
            chunk = unit[start:start + _WINDOW]
            sources = self._run_window(chunk)
            envelope = np.ones(chunk.size, dtype=np.float64)
            if start > 0:
                ov = min(_OVERLAP, chunk.size)
                reference = out[:, start:start + ov] / np.maximum(weight[start:start + ov], 1e-8)
                sources = sources[best_permutation(reference, sources[:, :ov])]
                envelope[:ov] = ramp[:ov]
            if start + _WINDOW < n:
                envelope[-_OVERLAP:] = ramp[::-1]
            out[:, start:start + chunk.size] += sources * envelope
            weight[start:start + chunk.size] += envelope
            if start + _WINDOW >= n:
                break
            start += stride
        out /= np.where(weight > 1e-8, weight, 1.0)

        rms_in = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
        result = []
        for src in out:
            rms = float(np.sqrt(np.mean(src ** 2)))
            result.append((src * (rms_in / rms if rms > 1e-12 else 0.0)).astype(np.float32))
        return result

    def separate(self, audio, sample_rate=None):
        """Separate a mixture: ``(sources, rate)``, or ``(main voice array, rate)``."""
        sources, rate = super().separate(audio, sample_rate)
        if not self._main_voice:
            return sources, rate
        return pick_main_voice(sources, rate, self._enrollment, self._embedder), rate


register_engine(EngineEntry(
    alias="mossformer2ss",
    adapter_class=MossFormer2SSAdapter,
    description=(
        "MossFormer2_SS_16K (ClearerVoice-Studio): splits a two-voice mixture into two "
        "signals at 16 kHz, over a fixed 2 s window with permutation alignment between "
        "windows. ONNX from OpenVoiceOS-Model-Exports/mossformer2-ss-onnx."
    ),
    input_sample_rate=_SR,
    output_sample_rate=_SR,
    license="Apache-2.0",
    extras="",
    kind="separate",
))
