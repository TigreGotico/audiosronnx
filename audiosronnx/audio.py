"""Audio I/O and resampling helpers (numpy core, soundfile for file I/O).

Everything in :mod:`audiosronnx` works internally with mono ``float32`` PCM in the
range ``[-1, 1]``. These helpers convert the shapes users pass in (a WAV path or a
numpy array of various dtypes) into that canonical form, and resample between rates.
"""
from __future__ import annotations

import io
import math
import os
import wave
from typing import Optional, Tuple, Union

import numpy as np

AudioLike = Union[str, bytes, bytearray, memoryview, np.ndarray]

#: frames that write_wav converts at a time
_PCM_BLOCK = 1 << 16


def _require_finite(x: np.ndarray) -> None:
    if not np.all(np.isfinite(x)):
        raise ValueError("audio contains NaN/inf")


def to_float32_mono(audio: Union[bytes, bytearray, memoryview, np.ndarray]) -> np.ndarray:
    """Convert audio of various dtypes/containers to mono float32 in [-1, 1].

    Accepts raw little-endian ``int16`` PCM bytes, or a numpy array of dtype
    ``int16`` / ``int32`` / ``uint8`` / ``float32`` / ``float64``. Multi-channel
    arrays (shape ``(n, channels)``) are downmixed by averaging channels. A 2-D
    array with ``shape[0] <= 8`` and ``shape[1] > 8``, or a NaN or infinite
    sample, raises ``ValueError``.
    """
    if isinstance(audio, (bytes, bytearray, memoryview)):
        return np.frombuffer(bytes(audio), dtype="<i2").astype(np.float32) / 32768.0

    if not isinstance(audio, np.ndarray):
        raise TypeError(f"audio must be bytes or np.ndarray, got {type(audio).__name__}")

    arr = audio
    if arr.ndim > 2:
        raise ValueError(f"audio array must be 1-D or 2-D, got {arr.ndim}-D")
    if arr.ndim == 2 and arr.shape[0] <= 8 and arr.shape[1] > 8:
        raise ValueError(
            f"array of shape {arr.shape} is channels-first, expected (samples, channels)"
        )

    if arr.dtype == np.float32:
        out = arr
    elif arr.dtype == np.float64:
        out = arr.astype(np.float32)
    elif arr.dtype == np.int16:
        out = arr.astype(np.float32) / 32768.0
    elif arr.dtype == np.int32:
        out = arr.astype(np.float32) / 2147483648.0
    elif arr.dtype == np.uint8:
        out = (arr.astype(np.float32) - 128.0) / 128.0
    else:
        raise TypeError(f"unsupported audio dtype: {arr.dtype}")

    if out.ndim == 2:
        # downmix after scaling so integer PCM is normalised per its own dtype
        out = out.mean(axis=1)

    _require_finite(out)
    return np.ascontiguousarray(out, dtype=np.float32)


def resample(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample mono float32 audio from ``src_sr`` to ``dst_sr``.

    Uses ``scipy.signal.resample_poly`` when SciPy is installed (the default for a
    full install), otherwise falls back to linear interpolation via
    :func:`numpy.interp`.
    """
    if src_sr == dst_sr or x.size == 0:
        return x.astype(np.float32, copy=False)
    try:
        from scipy.signal import resample_poly  # type: ignore
    except ImportError:
        n_out = int(round(x.shape[0] * dst_sr / src_sr))
        if n_out <= 0:
            return np.zeros(0, dtype=np.float32)
        src_idx = np.linspace(0.0, x.shape[0] - 1, num=n_out, dtype=np.float64)
        return np.interp(src_idx, np.arange(x.shape[0]), x).astype(np.float32)
    g = math.gcd(int(src_sr), int(dst_sr))
    up, down = int(dst_sr) // g, int(src_sr) // g
    return resample_poly(x, up, down).astype(np.float32)


def load_audio(audio: AudioLike, sample_rate: Optional[int] = None) -> Tuple[np.ndarray, int]:
    """Convert any accepted input to ``(mono float32, sample_rate)``.

    A path or WAV bytes (``RIFF....WAVE`` header) give the rate from the file.
    Raw ``int16`` PCM bytes and numpy arrays need ``sample_rate``.
    """
    if isinstance(audio, str):
        return read_wav(audio)
    if isinstance(audio, (bytes, bytearray, memoryview)):
        data = bytes(audio)
        if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
            return read_wav(io.BytesIO(data))
        if sample_rate is None:
            raise ValueError(
                "bytes input is not WAV: pass WAV bytes with a RIFF/WAVE header, "
                "or raw int16 PCM bytes with sample_rate="
            )
    elif sample_rate is None:
        raise ValueError("sample_rate is required when audio is not a file path or WAV bytes")
    return to_float32_mono(audio), int(sample_rate)


def read_wav(path) -> Tuple[np.ndarray, int]:
    """Read audio into mono float32. Returns ``(audio, sample_rate)``.

    Uses :mod:`soundfile` when available (handles WAV/FLAC/OGG and any subtype),
    otherwise falls back to the standard-library :mod:`wave` module for PCM WAV.
    """
    try:
        import soundfile as sf  # type: ignore

        if not isinstance(path, io.BytesIO) and not os.path.exists(path):
            raise ValueError(f"audio file not found: {path}")
        try:
            audio, sr = sf.read(path if isinstance(path, io.BytesIO) else str(path), dtype="float32", always_2d=False)
        except sf.SoundFileError as exc:
            raise ValueError(f"cannot read audio: {exc}") from exc
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        _require_finite(audio)
        return np.ascontiguousarray(audio, dtype=np.float32), int(sr)
    except ImportError:
        pass

    with wave.open(path if isinstance(path, io.BytesIO) else str(path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)
    return np.ascontiguousarray(arr, dtype=np.float32), sr


def write_wav(path: str, audio: np.ndarray, sample_rate: int) -> None:
    """Write float ``audio`` in [-1, 1] as 16-bit PCM WAV to ``path``.

    Samples out of range are clipped. An integer array raises ``TypeError``, and a
    NaN or infinite sample raises ``ValueError``.
    """
    audio = np.asarray(audio)
    if np.issubdtype(audio.dtype, np.integer):
        raise TypeError(f"write_wav needs float audio in [-1, 1], got {audio.dtype}")
    _require_finite(audio)
    # rounded here: libsndfile truncates float input, an error of up to one step
    pcm = np.empty(audio.shape, dtype="<i2")
    for start in range(0, len(audio), _PCM_BLOCK):
        block = audio[start:start + _PCM_BLOCK].astype(np.float64)
        pcm[start:start + _PCM_BLOCK] = np.clip(np.round(block * 32768.0), -32768, 32767)
    try:
        import soundfile as sf  # type: ignore

        sf.write(str(path), pcm, int(sample_rate), subtype="PCM_16")
        return
    except ImportError:
        pass

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
