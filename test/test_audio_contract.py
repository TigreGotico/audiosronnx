"""The "audio in" contract: one test per input case.

The speech ONNX libraries share this list of cases, so that the same audio gives the
same float32 mono samples in each of them. Array cases go through
``load_audio(x, sample_rate=16000)``, file cases through ``load_audio(path)`` and
write cases through ``write_wav``. The resampling cases run on the two resamplers
of the package.
"""
from __future__ import annotations

import wave

import numpy as np
import pytest
import scipy.io.wavfile
import soundfile as sf

from audiosronnx._kaiser import kaiser_resample
from audiosronnx.audio import load_audio, resample, write_wav

SR = 16000
#: Half a least significant bit, the largest error of a correct integer quantisation.
LSB16, LSB8 = 0.51 / 32768, 0.51 / 128

resamplers = pytest.mark.parametrize("resampler", [resample, kaiser_resample])


def _tone(freq: float, sr: int = SR, amp: float = 0.5) -> np.ndarray:
    """One second of a sine."""
    return amp * np.sin(2 * np.pi * freq * np.arange(sr) / sr)


def _amplitude(x: np.ndarray, freq: float, sr: int) -> float:
    """Amplitude of the ``freq`` component of ``x``, without the 50 ms at each edge."""
    edge = sr // 20
    t = np.arange(len(x))[edge:-edge] / sr
    window = np.hanning(len(t))
    spectrum = np.sum(x[edge:-edge] * window * np.exp(-2j * np.pi * freq * t))
    return float(2 * np.abs(spectrum) / np.sum(window))


def _write_pcm(path, frames: bytes, sample_width: int, channels: int = 1, sr: int = SR):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sr)
        wf.writeframes(frames)
    return str(path)


def _assert_audio(result, expected: np.ndarray, atol: float = 1e-6, sr: int = SR):
    x, out_sr = result
    assert out_sr == sr
    assert x.dtype == np.float32
    assert x.shape == expected.shape
    np.testing.assert_allclose(x, expected, rtol=0, atol=atol)


def _load(x: np.ndarray):
    return load_audio(x, sample_rate=SR)


TONE = _tone(440)
LEFT, RIGHT = _tone(440), _tone(1000, amp=0.25)
STEREO = np.stack([LEFT, RIGHT], axis=1)
MONO_OF_STEREO = (LEFT + RIGHT) / 2


# --------------------------------------------------------------------------- arrays

def test_dtype_float32():
    _assert_audio(_load(TONE.astype(np.float32)), TONE)


def test_dtype_float64():
    _assert_audio(_load(TONE.astype(np.float64)), TONE)


def test_dtype_int16():
    x = np.round(TONE * 32768).astype(np.int16)
    _assert_audio(_load(x), TONE, atol=LSB16)


def test_dtype_int32():
    x = np.round(TONE * 2147483648).astype(np.int32)
    _assert_audio(_load(x), TONE)


def test_dtype_uint8():
    x = np.round(TONE * 128 + 128).astype(np.uint8)
    _assert_audio(_load(x), TONE, atol=LSB8)


def test_int16_stereo():
    x = np.round(STEREO * 32768).astype(np.int16)
    _assert_audio(_load(x), MONO_OF_STEREO, atol=LSB16)


def test_int16_one_channel():
    x = np.round(TONE * 32768).astype(np.int16)[:, None]
    _assert_audio(_load(x), TONE, atol=LSB16)


def test_float32_stereo():
    _assert_audio(_load(STEREO.astype(np.float32)), MONO_OF_STEREO)


def test_float32_one_channel():
    _assert_audio(_load(TONE.astype(np.float32)[:, None]), TONE)


@pytest.mark.parametrize("dtype", [np.float32, np.int16])
@pytest.mark.parametrize("channels", [1, 2])
def test_channels_first(channels, dtype):
    scale = 32767 if dtype == np.int16 else 1
    x = (STEREO[:, :channels] * scale).astype(dtype).T
    with pytest.raises(ValueError, match="channels-first"):
        _load(x)


def test_array_without_rate():
    with pytest.raises(ValueError, match="sample_rate is required"):
        load_audio(TONE.astype(np.float32))


@pytest.mark.xfail(strict=True, reason="4a.07")
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("index", [0, 5, -1])
def test_nan_sample(index, dtype):
    x = TONE.astype(dtype)
    x[index] = np.nan
    with pytest.raises(ValueError, match="audio contains NaN/inf"):
        _load(x)


@pytest.mark.xfail(strict=True, reason="4a.07")
@pytest.mark.parametrize("value", [np.inf, -np.inf])
@pytest.mark.parametrize("index", [0, 5, -1])
def test_inf_sample(index, value):
    x = TONE.astype(np.float32)
    x[index] = value
    with pytest.raises(ValueError, match="audio contains NaN/inf"):
        _load(x)


def test_empty_array():
    x = np.zeros(0, np.float32)
    _assert_audio(_load(x), x)
    assert resample(x, 48000, SR).shape == (0,)
    assert kaiser_resample(x, 48000, SR).shape == (0,)


def test_one_sample():
    x = np.array([0.25], np.float32)
    _assert_audio(_load(x), x)
    assert resample(x, 48000, SR).shape == (1,)
    assert kaiser_resample(x, 48000, SR).shape == (1,)


def test_zeros():
    x = np.zeros(SR, np.float32)
    _assert_audio(_load(x), x, atol=0)


def test_dc_offset():
    x = np.full(48000, 0.3, np.float32)
    _assert_audio(load_audio(x, sample_rate=48000), x, atol=0, sr=48000)
    for resampler in (resample, kaiser_resample):
        y = resampler(x, 48000, SR)
        np.testing.assert_allclose(y[800:-800], 0.3, rtol=0, atol=1e-3)


def test_clipped():
    x = np.clip(_tone(440, amp=3.0), -1, 1).astype(np.float32)
    _assert_audio(_load(x), x, atol=0)


def test_readonly_array():
    x = np.round(TONE * 32768).astype(np.int16)
    x.flags.writeable = False
    _assert_audio(_load(x), TONE, atol=LSB16)


def test_noncontiguous_array():
    x = STEREO.astype(np.float32)[:, 1]
    assert not x.flags.c_contiguous
    _assert_audio(_load(x), RIGHT)


@pytest.mark.parametrize("source", [
    TONE.astype(np.float32), TONE, (TONE * 32767).astype(np.int16), STEREO.astype(np.float32),
], ids=["float32", "float64", "int16", "float32_stereo"])
def test_caller_array_unmodified(tmp_path, source):
    x = source.copy()
    mono, _ = _load(x)
    resample(mono, SR, 8000)
    kaiser_resample(mono, SR, 8000)
    if x.dtype != np.int16:
        write_wav(str(tmp_path / "a.wav"), x, SR)
    np.testing.assert_array_equal(x, source)


# --------------------------------------------------------------------------- resampling

@resamplers
@pytest.mark.parametrize("sr", [8000, 16000, 22050, 44100, 48000])
def test_resample_length_and_level(resampler, sr):
    x = resampler(_tone(1000, sr=sr).astype(np.float32), sr, SR)
    assert x.shape == (SR,)
    # sample by sample, away from the edges: a shift of one sample is an error of 0.19
    np.testing.assert_allclose(x[800:-800], _tone(1000)[800:-800], rtol=0, atol=2e-3)


@resamplers
@pytest.mark.parametrize(("sr", "freq"), [(48000, 11000), (44100, 11000), (22050, 9500)])
def test_resample_tone_above_nyquist(resampler, sr, freq):
    x = resampler(_tone(freq, sr=sr).astype(np.float32), sr, SR)
    assert len(x) == SR
    # the edges hold the transient of a tone that starts and stops at once
    assert np.sqrt(np.mean(x[800:-800] ** 2)) < 1e-3


@resamplers
@pytest.mark.parametrize(("sr", "target_sr", "freq"), [(8000, 16000, 3000), (16000, 24000, 6000)])
def test_upsample_imaging(resampler, sr, target_sr, freq):
    x = resampler(_tone(freq, sr=sr).astype(np.float32), sr, target_sr)
    level = _amplitude(x, freq, target_sr)
    image = _amplitude(x, sr - freq, target_sr)
    assert level == pytest.approx(0.5, abs=0.005)
    assert 20 * np.log10(image / level) < -40


# --------------------------------------------------------------------------- files

def test_wav_8bit(tmp_path):
    frames = np.round(TONE * 128 + 128).astype(np.uint8).tobytes()
    path = _write_pcm(tmp_path / "a.wav", frames, sample_width=1)
    _assert_audio(load_audio(path), TONE, atol=LSB8)


def test_wav_16bit(tmp_path):
    frames = np.round(TONE * 32768).astype("<i2").tobytes()
    path = _write_pcm(tmp_path / "a.wav", frames, sample_width=2)
    _assert_audio(load_audio(path), TONE, atol=LSB16)


def test_wav_32bit_int(tmp_path):
    frames = np.round(TONE * 2147483648).astype("<i4").tobytes()
    path = _write_pcm(tmp_path / "a.wav", frames, sample_width=4)
    _assert_audio(load_audio(path), TONE)


def test_wav_24bit(tmp_path):
    samples = np.round(TONE * 8388608).astype("<i4")
    frames = samples.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    path = _write_pcm(tmp_path / "a.wav", frames, sample_width=3)
    _assert_audio(load_audio(path), TONE)


def test_wav_float32(tmp_path):
    path = str(tmp_path / "a.wav")
    scipy.io.wavfile.write(path, SR, TONE.astype(np.float32))
    _assert_audio(load_audio(path), TONE)


def test_wav_float64(tmp_path):
    path = str(tmp_path / "a.wav")
    scipy.io.wavfile.write(path, SR, TONE.astype(np.float64))
    _assert_audio(load_audio(path), TONE)


def test_wav_stereo(tmp_path):
    frames = np.round(STEREO * 32768).astype("<i2").tobytes()
    path = _write_pcm(tmp_path / "16bit.wav", frames, sample_width=2, channels=2)
    _assert_audio(load_audio(path), MONO_OF_STEREO, atol=LSB16)
    frames = np.round(STEREO * 128 + 128).astype(np.uint8).tobytes()
    path = _write_pcm(tmp_path / "8bit.wav", frames, sample_width=1, channels=2)
    _assert_audio(load_audio(path), MONO_OF_STEREO, atol=LSB8)


def test_wav_wrong_extension(tmp_path):
    frames = np.round(TONE * 32768).astype("<i2").tobytes()
    path = _write_pcm(tmp_path / "a.txt", frames, sample_width=2)
    _assert_audio(load_audio(path), TONE, atol=LSB16)


def test_wav_zero_frames(tmp_path):
    path = _write_pcm(tmp_path / "a.wav", b"", sample_width=2, sr=22050)
    _assert_audio(load_audio(path), np.zeros(0), sr=22050)


@pytest.mark.xfail(strict=True, reason="4a.07")
def test_wav_garbage_file(tmp_path):
    path = tmp_path / "a.wav"
    path.write_bytes(b"this is not audio" * 100)
    with pytest.raises(ValueError, match="cannot read audio"):
        load_audio(str(path))


@pytest.mark.xfail(strict=True, reason="4a.07")
def test_wav_missing_file(tmp_path):
    with pytest.raises(ValueError, match="audio file not found"):
        load_audio(str(tmp_path / "missing.wav"))


@pytest.mark.xfail(strict=True, reason="4a.07")
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_wav_non_finite_file(tmp_path, value):
    path = str(tmp_path / "a.wav")
    scipy.io.wavfile.write(path, SR, np.array([0.1, value], np.float32))
    with pytest.raises(ValueError, match="audio contains NaN/inf"):
        load_audio(path)


# --------------------------------------------------------------------------- writing

@pytest.mark.xfail(strict=True, reason="4a.07")
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_write_roundtrip(tmp_path, dtype):
    path = str(tmp_path / "a.wav")
    write_wav(path, TONE.astype(dtype), SR)
    assert sf.info(path).subtype == "PCM_16"
    _assert_audio(load_audio(path), TONE, atol=LSB16)
    # out of range is clipped; +1.0 is one step above the largest int16
    write_wav(path, np.array([4.0, -4.0], dtype), SR)
    assert load_audio(path)[0].tolist() == [32767 / 32768, -1.0]


@pytest.mark.xfail(strict=True, reason="4a.07")
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_write_nan(tmp_path, value):
    path = tmp_path / "a.wav"
    with pytest.raises(ValueError, match="audio contains NaN/inf"):
        write_wav(str(path), np.array([0.1, value], np.float32), SR)
    assert not path.exists()


@pytest.mark.xfail(strict=True, reason="4a.07")
@pytest.mark.parametrize("dtype", [np.int16, np.int32, np.uint8])
def test_write_int16_array(tmp_path, dtype):
    path = tmp_path / "a.wav"
    with pytest.raises(TypeError, match=f"write_wav needs float audio.*{dtype.__name__}"):
        write_wav(str(path), np.array([100, 120], dtype), SR)
    assert not path.exists()
