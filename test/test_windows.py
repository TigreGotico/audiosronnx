"""The windows of the fixed-window engines cover a clip with no window inside another."""
import numpy as np
import pytest

from audiosronnx.engines import metadenoiser, mossformergan, voicefixer

_VF = voicefixer._WINDOW_SAMPLES
_VF_OVERLAP = voicefixer._OVERLAP_FRAMES * voicefixer._HOP
_VF_STRIDE = _VF - _VF_OVERLAP
_MF = mossformergan._FRAMES
_MF_OVERLAP = mossformergan._OVERLAP_FRAMES
_MF_STRIDE = _MF - _MF_OVERLAP
_MD = metadenoiser._WINDOW
_MD_OVERLAP = metadenoiser._OVERLAP
_MD_STRIDE = _MD - _MD_OVERLAP


def _lengths(window, stride):
    """Around the end of one window, of two, and of three."""
    edges = [window, window + stride, window + 2 * stride]
    return [stride, stride + 1] + [e + d for e in edges for d in (-1, 0, 1, 10)]


def _assert_covers(windows, n, size, hop=1):
    """Windows from 0 to ``n``, each one further than the last, the starts on the hop grid.

    Each window is full, except that the last one can miss less than one hop.
    """
    starts = [start for start, _ in windows]
    assert all(start % hop == 0 for start in starts)
    assert [length for _, length in windows] == [min(size, n - start) for start in starts]
    assert starts[0] == 0 and starts[-1] == max(n + -n % hop - size, 0)
    assert all(0 < b - a <= size for a, b in zip(starts, starts[1:]))


def _voicefixer(monkeypatch, restore):
    engine = voicefixer.VoiceFixerAdapter()
    monkeypatch.setattr(engine, "_ensure_models", lambda: None)
    monkeypatch.setattr(engine, "_restore_window", restore)
    return engine


@pytest.mark.parametrize("n", [
    pytest.param(n, marks=pytest.mark.xfail(strict=True, reason="the last window starts off the mel grid")) if n > _VF and n % voicefixer._HOP else n
    for n in _lengths(_VF, _VF_STRIDE)])
def test_voicefixer_windows(monkeypatch, n):
    x = (np.arange(n) / n).astype(np.float32)  # each value tells its position
    windows = []

    def identity(chunk):
        windows.append((round(float(chunk[0]) * n), chunk.size))
        return chunk

    out, _ = _voicefixer(monkeypatch, identity).denoise(x, voicefixer._SR)
    _assert_covers(windows, n, _VF, voicefixer._HOP)
    assert out.size == n
    np.testing.assert_allclose(out, x, atol=1e-6)


@pytest.mark.xfail(strict=True, reason="the last window starts off the mel grid")
@pytest.mark.parametrize("off_grid", [1, 110, 220, 330, 440])
def test_voicefixer_windows_keep_the_phase_of_a_tone(monkeypatch, off_grid):
    # A vocoder reads mel frames on the grid of its window and no input phase. So this fake
    # makes a 100 Hz tone, one period in each hop, from the first sample of its window.
    def tone(size):
        return np.sin(2 * np.pi * np.arange(size) / voicefixer._HOP).astype(np.float32)

    x = tone(_VF + 100 * voicefixer._HOP + off_grid)
    engine = _voicefixer(monkeypatch, lambda chunk: tone(chunk.size))
    out, _ = engine.denoise(x, voicefixer._SR)
    np.testing.assert_allclose(out, x, atol=1e-5)


def test_voicefixer_clip_that_ends_with_a_window_keeps_the_plain_crossfade(monkeypatch):
    calls = []

    def gain(chunk):
        calls.append(chunk.size)
        return chunk * len(calls)  # window 1 is left as it is, window 2 is doubled

    n = _VF + _VF_STRIDE
    out, _ = _voicefixer(monkeypatch, gain).denoise(np.full(n, 0.1, np.float32), voicefixer._SR)
    expected = np.full(n, 0.1)
    expected[_VF_STRIDE:_VF] *= 1.0 + np.linspace(0.0, 1.0, _VF_OVERLAP)
    expected[_VF:] *= 2.0
    np.testing.assert_allclose(out, expected, atol=1e-6)


@pytest.mark.parametrize("n", _lengths(_MD, _MD_STRIDE))
def test_metadenoiser_windows(monkeypatch, n):
    x = (np.arange(n) / n).astype(np.float32)  # each value tells its position
    windows = []

    def identity(chunk):
        windows.append((round(float(chunk[0]) * n), chunk.size))
        return chunk

    engine = metadenoiser.MetaDenoiserAdapter()
    monkeypatch.setattr(engine, "_ensure_models", lambda: None)
    monkeypatch.setattr(engine, "_run_window", identity)
    out, _ = engine.denoise(x, metadenoiser._SR)
    _assert_covers(windows, n, _MD)
    assert out.size == n
    np.testing.assert_allclose(out, x, atol=1e-6)
    if n <= _MD:
        assert np.array_equal(out, x)


@pytest.mark.parametrize("total", _lengths(_MF, _MF_STRIDE))
def test_mossformergan_windows(monkeypatch, total):
    # one spectrum frame holds its own number, so a block tells where it starts
    spec = np.tile(np.arange(1, total + 1, dtype=np.complex128), (201, 1))
    windows, restored = [], []

    def identity(block):
        windows.append((round(block[0, 0, 0] ** (1 / mossformergan._COMPRESS)) - 1,
                        block.shape[1]))
        return block

    def istft(spectrum, length, **_):
        restored.append(spectrum)
        return np.zeros(length)

    engine = mossformergan.MossFormerGANAdapter()
    monkeypatch.setattr(engine, "_ensure_models", lambda: None)
    monkeypatch.setattr(engine, "_run_window", identity)
    monkeypatch.setattr(mossformergan, "stft", lambda *_, **__: spec)
    monkeypatch.setattr(mossformergan, "istft", istft)
    n = (total - 1) * mossformergan._HOP
    out, _ = engine.denoise(np.full(n, 0.1, np.float32), mossformergan._SR)
    _assert_covers(windows, total, _MF)
    assert out.size == n
    np.testing.assert_allclose(restored[0], spec, rtol=1e-9)


@pytest.mark.parametrize("window, overlap", [
    (_VF, _VF_OVERLAP), (_MF, _MF_OVERLAP), (_MD, _MD_OVERLAP)])
def test_weights_sum_to_one(window, overlap):
    from audiosronnx._windows import crossfade_windows

    for n in _lengths(window, window - overlap):
        total = np.zeros(max(n, window))
        for start, weight in crossfade_windows(n, window, overlap):
            total[start:start + window] += weight
        np.testing.assert_allclose(total, 1.0, atol=1e-12)
