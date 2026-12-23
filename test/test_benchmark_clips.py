"""The clip manifest and the conditions of the board, on synthetic clips and no network."""
import numpy as np
import pytest

from benchmarks import clips, mix

SR = 16000


def _signal(seed: int, seconds: float = 0.25) -> np.ndarray:
    return (0.1 * np.random.default_rng(seed).standard_normal(int(SR * seconds))).astype(np.float32)


def _vctk_row(speaker: str, text: int) -> dict:
    return {"speaker_id": speaker, "text_id": str(text), "audio": _signal(int(speaker[1:]) * 100 + text)}


@pytest.fixture
def stream(monkeypatch):
    """Stand in for the dataset: the rows are the decoded audio. Gives the calls made."""
    rows, calls = [], []

    def fake(clip_set, seed=None, buffer_size=None):
        calls.append(seed)
        return iter(rows)

    monkeypatch.setattr(clips, "_stream", fake)
    monkeypatch.setattr(clips, "_extract_audio", lambda cell: (cell, SR))
    return rows, calls


def test_a_speaker_gives_five_clips_at_most(stream):
    rows, _ = stream
    rows += [_vctk_row("p1", t) for t in range(8)] + [_vctk_row("p2", t) for t in range(8)]
    manifest = clips.build_manifest("vctk", 7, seed=3)
    assert [c["id"] for c in manifest["clips"]] == ["p1_0", "p1_1", "p1_2", "p1_3", "p1_4", "p2_0", "p2_1"]
    assert [c["rows"] for c in manifest["clips"]][-1] == [9]
    assert manifest["clips"][0]["seconds"] == 0.25


def test_a_pair_has_two_speakers(stream):
    rows, _ = stream
    rows += [_vctk_row(s, t) for s, t in [("p1", 0), ("p1", 1), ("p2", 0), ("p3", 0), ("p4", 0)]]
    manifest = clips.build_manifest("vctk_pairs", 2, seed=3)
    assert [(c["id"], c["rows"]) for c in manifest["clips"]] == [("p1_0+p2_0", [0, 2]), ("p3_0+p4_0", [3, 4])]


def test_a_silent_residual_stops_the_manifest(stream):
    rows, _ = stream
    rows.append({"id": "p1_1", "clean": _signal(1), "noisy": _signal(1)})
    with pytest.raises(ValueError, match="p1_1: the noisy-clean residual is silent"):
        clips.build_manifest("voicebank", 1, seed=3)


def test_clips_come_from_the_cache_after_the_first_read(stream, tmp_path):
    rows, calls = stream
    rows += [_vctk_row("p1", t) for t in range(4)]
    manifest = clips.build_manifest("vctk", 4, seed=3)
    calls.clear()
    first = list(clips.load_clips(manifest, [1, 3], tmp_path))
    again = list(clips.load_clips(manifest, [1, 3], tmp_path))
    assert calls == [3]
    assert [(c.position, c.id) for c in again] == [(1, "p1_1"), (3, "p1_3")]
    np.testing.assert_array_equal(again[1].clean, rows[3]["audio"])
    np.testing.assert_array_equal(first[1].clean, rows[3]["audio"])


def test_a_stream_that_differs_from_the_manifest_stops_the_run(stream, tmp_path):
    rows, _ = stream
    rows += [_vctk_row("p1", t) for t in range(2)]
    manifest = clips.build_manifest("vctk", 2, seed=3)
    rows.reverse()
    with pytest.raises(ValueError, match="'p1_1' where the manifest names 'p1_0'"):
        list(clips.load_clips(manifest, [0, 1], tmp_path))


def test_parts_split_the_limit_without_overlap():
    parts = [clips.select(100, limit=10, part=(i, 3)) for i in (1, 2, 3)]
    assert parts == [[0, 3, 6, 9], [1, 4, 7], [2, 5, 8]]
    assert clips.select(5, limit=50) == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        clips.select(5, part=(4, 3))


def test_stats_gives_the_durations_of_a_manifest():
    manifest = {"set": "vctk", "clips": [{"id": "p1_0", "seconds": 2.0}, {"id": "p2_0", "seconds": 5.0}]}
    assert clips.stats(manifest) == "vctk: 2 clips, 2 speakers, total 7.0 s, mean 3.50 s, min 2.00 s, max 5.00 s"


def _clip(position: int = 0) -> clips.Clip:
    clean = _signal(1, 1.0)
    return clips.Clip(position, "p1_0", SR, clean, noisy=clean + 0.3 * _signal(2, 1.0), second=_signal(3, 0.5))


def _snr(reference: np.ndarray, mixed: np.ndarray) -> float:
    r, m = reference.astype(np.float64), mixed.astype(np.float64)
    return 10 * np.log10(np.sum(r ** 2) / np.sum((m - r) ** 2))


@pytest.mark.parametrize("snr", [0, 5, 10, 20])
def test_the_mixture_has_the_snr_that_it_claims(snr):
    mixed, rate, (ref,) = mix.degrade(f"snr{snr}", _clip(), seed=1)
    assert rate == SR
    assert _snr(ref, mixed) == pytest.approx(snr, abs=0.01)


def test_a_loud_mixture_is_scaled_with_its_reference():
    clip = _clip()
    clip.clean, clip.noisy = clip.clean * 8, clip.noisy * 8
    mixed, _, (ref,) = mix.degrade("snr0", clip, seed=1)
    assert np.abs(mixed).max() <= 1.0 and np.abs(ref).max() <= 1.0
    assert _snr(ref, mixed) == pytest.approx(0, abs=0.01)


def test_clean_and_noisy_pass_the_audio_through():
    clip = _clip()
    np.testing.assert_array_equal(mix.degrade("clean", clip, 1)[0], clip.clean)
    np.testing.assert_array_equal(mix.degrade("noisy", clip, 1)[0], clip.noisy)


@pytest.mark.parametrize("condition, rate", [("sr8k", 8000), ("sr16k", 16000)])
def test_an_extension_input_is_at_the_narrow_rate(condition, rate):
    clip = _clip()
    clip.sr = 48000
    narrow, input_rate, (ref,) = mix.degrade(condition, clip, 1)
    assert input_rate == rate
    assert len(narrow) == pytest.approx(len(ref) * rate / 48000, abs=1)


def test_restore_depends_on_seed_and_position_only():
    one, two = mix.degrade("restore", _clip(), 7)[0], mix.degrade("restore", _clip(), 7)[0]
    np.testing.assert_array_equal(one, two)
    assert not np.array_equal(one, mix.degrade("restore", _clip(1), 7)[0])


def test_the_speakers_of_a_mixture_have_equal_power():
    mixed, _, (first, second) = mix.degrade("sep0db", _clip(), 1)
    assert len(mixed) == len(first) == len(second) == SR // 2
    assert np.mean(second ** 2) == pytest.approx(np.mean(first ** 2), rel=1e-4)
    np.testing.assert_allclose(mixed, first + second, atol=1e-6)


def test_every_condition_names_a_set():
    assert set(mix.CONDITIONS.values()) <= set(clips.SETS)
    for condition in mix.CONDITIONS:
        clip = _clip()
        assert mix.degrade(condition, clip, 1)[2]
