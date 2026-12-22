"""Inworld voice isolator adapter: ``inworld``.

Inworld's *Voice Isolator v1* (offline model, 64 M parameters) keeps the main speaker of a
48 kHz recording and removes noise, music and background voices. It is a band-split
dual-path network over the STFT: attention along time, and Mamba scans along time and
across bands. It is not the 16 kHz Scicom model of
:mod:`~audiosronnx.engines.voiceisolator`, which keeps a speaker chosen by enrollment.

One graph, with the STFT outside it, in numpy::

    spectrum[1, 1025, T, 2]  ->  correction[1, 1025, T, 2]      (real, imag)
    voice = audio + istft(correction)

Windows
-------
A clip of 8 s or less is a single pass. A longer clip runs in 8 s windows with 2 s linear
crossfades. The last window ends at the end of the clip, so every window is a full one.

ONNX artifact: ``Younicorn/voice-isolator-ONNX`` (Apache-2.0), a third-party export of the
upstream weights. ``conversion/check_inworld.py`` compares it with the upstream torch code.

Reference
---------
- https://github.com/inworld-ai/voice-isolator  (Apache-2.0)
- https://huggingface.co/inworld/voice-isolator  (Apache-2.0)
"""
from __future__ import annotations

import os
from typing import Iterator, List, Optional, Tuple

import numpy as np

from audiosronnx._kaiser import kaiser_resample
from audiosronnx._stft import istft, stft
from audiosronnx.base import Denoiser, EngineEntry, register_engine
from audiosronnx.resolver import resolve

_HF_REPO = "Younicorn/voice-isolator-ONNX"
_HF_REVISION: Optional[str] = "c0363c48959ab35b14c8cf72dae3d9e93dfb074d"
_ONNX = "onnx/model.onnx"

_SR = 48000
_N_FFT = 2048
_HOP = 480
_WINDOW = 8 * _SR
_OVERLAP = 2 * _SR


def _windows(n: int) -> Iterator[Tuple[int, np.ndarray]]:
    """The start and the crossfade weights of each window over ``n`` > ``_WINDOW`` samples."""
    starts = list(range(0, n - _WINDOW, _WINDOW - _OVERLAP)) + [n - _WINDOW]
    ramp = np.linspace(0.0, 1.0, _OVERLAP, dtype=np.float32)
    for i, start in enumerate(starts):
        weight = np.ones(_WINDOW, dtype=np.float32)
        if i > 0:
            # the last window reaches back past the crossfade: it is silent up to there
            fade_in = starts[i - 1] + _WINDOW - _OVERLAP - start
            weight[:fade_in] = 0.0
            weight[fade_in:fade_in + _OVERLAP] = ramp
        if start + _WINDOW < n:
            weight[-_OVERLAP:] = ramp[::-1]
        yield start, weight


class InworldAdapter(Denoiser):
    """Inworld Voice Isolator v1, 48 kHz, offline.

    Parameters
    ----------
    providers:
        onnxruntime execution providers (default CPU).
    cache_dir:
        Override the model download cache directory.
    revision:
        Hugging Face revision of the graph (default: the pinned commit).
    onnx_path:
        Use a local graph instead of the download.
    """

    input_sample_rate = _SR

    def __init__(
        self,
        *,
        providers: Optional[List[str]] = None,
        cache_dir: Optional[str] = None,
        revision: Optional[str] = None,
        onnx_path: Optional[str] = None,
        **cfg,
    ):
        super().__init__(**cfg)
        self._providers = providers
        self._cache_dir = cache_dir
        self._revision = revision if revision is not None else _HF_REVISION
        self._onnx_path = onnx_path
        self._sess = None

    def _ensure_models(self) -> None:
        if self._sess is not None:
            return
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = os.cpu_count() or 4
        opts.enable_cpu_mem_arena = False    # the arena adds gigabytes to the peak memory
        opts.log_severity_level = 3      # the graph has hundreds of unused constants to warn of
        path = self._onnx_path or resolve(
            _ONNX, hf_repo=_HF_REPO, revision=self._revision, cache_dir=self._cache_dir)
        self._sess = ort.InferenceSession(
            path, sess_options=opts, providers=self._providers or ["CPUExecutionProvider"])

    def _run_window(self, x: np.ndarray) -> np.ndarray:
        """The voice in one 48 kHz block of at most ``_WINDOW`` samples."""
        half = _N_FFT // 2
        # upstream pads with zeros where the block is too short to reflect
        padded = np.pad(x, half, mode="reflect" if x.size > half else "constant")
        spec = stft(padded, _N_FFT, _HOP, _N_FFT, center=False)       # [F, T]
        feed = np.stack([spec.real, spec.imag], axis=-1)[None]
        out = self._sess.run(None, {"spectrum": feed})[0][0]
        correction = istft(out[..., 0] + 1j * out[..., 1], _N_FFT, _HOP, _N_FFT,
                           center=False)
        # the frames reach past the last whole hop, so the tail is synthesised too
        return x + correction[half:half + x.size]

    def _denoise_array(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        self._ensure_models()
        x = np.nan_to_num(np.asarray(audio, dtype=np.float32).reshape(-1),
                          nan=0.0, posinf=0.0, neginf=0.0)
        # torchaudio's "kaiser_best" preset, the resampler of the upstream pipeline
        x = kaiser_resample(x, sample_rate, _SR, lowpass_filter_width=64,
                            rolloff=0.9475937167399596)
        if x.size <= _WINDOW:
            return self._run_window(x)
        voice = np.zeros(x.size, dtype=np.float32)
        total = np.zeros(x.size, dtype=np.float32)
        for start, weight in _windows(x.size):
            block = slice(start, start + _WINDOW)
            voice[block] += self._run_window(x[block]) * weight
            total[block] += weight
        return voice / total


register_engine(EngineEntry(
    alias="inworld",
    adapter_class=InworldAdapter,
    description=(
        "Inworld Voice Isolator v1: keeps the main speaker, removes noise, music and "
        "background voices. 48 kHz band-split network with attention and Mamba, run in 8 s "
        "windows. ONNX from Younicorn/voice-isolator-ONNX. (Inworld AI, Apache-2.0)"
    ),
    input_sample_rate=_SR,
    output_sample_rate=_SR,
    license="Apache-2.0",
    extras="",
    kind="denoise",
))
