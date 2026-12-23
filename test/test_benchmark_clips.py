"""The clip manifest and the conditions of the board, on synthetic clips and no network."""
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import clips, mix

SR = 16000


def _signal(seed: int, seconds: float = 0.25) -> np.ndarray:
    return (0.1 * np.random.default_rng(seed).standard_normal(int(SR * seconds))).astype(np.float32)


def _vctk_row(speaker: str, text: int, mic: int = 1) -> dict:
    return {"speaker_id": speaker, "file": f"/x/{speaker}/{speaker}_{text:03d}_mic{mic}.flac",
            "audio": _signal(int(speaker[1:]) * 1000 + text * 10 + mic)}


class _Table:
    """A parquet file in memory, four rows to a row group."""

    def __init__(self, rows: list, reads: list):
        self.groups = [rows[i:i + 4] for i in range(0, len(rows), 4)]
        self.reads = reads
        self.num_row_groups = len(self.groups)
        self.metadata = SimpleNamespace(row_group=lambda g: SimpleNamespace(num_rows=len(self.groups[g])))

    def _take(self, rows, columns):
        return SimpleNamespace(to_pylist=lambda: [{c: row[c] for c in columns} for row in rows])

    def read(self, columns):
        return self._take([row for group in self.groups for row in group], columns)

    def read_row_group(self, group, columns):
        self.reads.append(group)
        return self._take(self.groups[group], columns)


@pytest.fixture
def dataset(monkeypatch):
    """Stand in for the Hub: the rows hold decoded audio. Gives them and the groups read."""
    rows, reads = [], []
    monkeypatch.setattr(clips, "_files", lambda clip_set: ["a.parquet"])
    monkeypatch.setattr(clips, "_parquet", lambda clip_set, name: _Table(rows, reads))
    monkeypatch.setattr(clips, "_extract_audio", lambda cell: (cell, SR))
    return rows, reads


def _ids(manifest: dict) -> list:
    return [c["id"] for c in manifest["clips"]]


def test_an_utterance_is_read_from_the_first_microphone(dataset, tmp_path):
    rows, _ = dataset
    rows += [_vctk_row("p1", 1, mic=2), _vctk_row("p1", 1, mic=1)]
    manifest = clips.build_manifest("vctk", 1, 3, tmp_path)
    assert _ids(manifest) == ["p1_001_mic1"]
    (clip,) = clips.load_clips(manifest, [0], tmp_path)
    np.testing.assert_array_equal(clip.clean, rows[1]["audio"])


def test_the_seed_fixes_the_sample_of_the_whole_split(dataset, tmp_path):
    rows, _ = dataset
    rows += [_vctk_row(f"p{s}", 1) for s in range(1, 41)]
    one = _ids(clips.build_manifest("vctk", 5, 3, tmp_path))
    assert one == _ids(clips.build_manifest("vctk", 5, 3, tmp_path))
    assert one != _ids(clips.build_manifest("vctk", 5, 4, tmp_path))
    assert one != [f"p{s}_001_mic1" for s in range(1, 6)]


def test_a_speaker_gives_five_clips_at_most(dataset, tmp_path):
    rows, _ = dataset
    rows += [_vctk_row("p1", t) for t in range(20)] + [_vctk_row("p2", t) for t in range(2)]
    ids = _ids(clips.build_manifest("vctk", 7, 3, tmp_path))
    assert sorted(i.split("_")[0] for i in ids) == ["p1"] * 5 + ["p2"] * 2


def test_a_pair_has_two_speakers(dataset, tmp_path):
    rows, _ = dataset
    rows += [_vctk_row(f"p{s}", t) for s in range(1, 5) for t in range(3)]
    manifest = clips.build_manifest("vctk_pairs", 3, 3, tmp_path)
    for clip, entry in zip(clips.load_clips(manifest, [0, 1, 2], tmp_path), manifest["clips"]):
        first, second = entry["id"].split("+")
        assert first.split("_")[0] != second.split("_")[0]
        assert clip.second is not None and not np.array_equal(clip.clean, clip.second)


def test_one_sample_of_residual_stops_the_manifest(dataset, tmp_path):
    rows, _ = dataset
    noisy = _signal(1, 1.0)
    noisy[0] += 0.001
    rows.append({"id": "p1_001", "clean": _signal(1, 1.0), "noisy": noisy})
    with pytest.raises(ValueError, match="p1_001: the noisy-clean residual is silent"):
        clips.build_manifest("voicebank", 1, 3, tmp_path)


def test_the_cache_is_read_after_the_first_download(dataset, tmp_path):
    rows, reads = dataset
    rows += [_vctk_row(f"p{s}", 1) for s in range(1, 9)]
    manifest = clips.build_manifest("vctk", 8, 3, tmp_path)
    assert sorted(reads) == [0, 1]  # each row group once
    assert manifest["clips"][0]["seconds"] == 0.25
    reads.clear()
    assert [c.id for c in clips.load_clips(manifest, [1, 3], tmp_path)] == [_ids(manifest)[1], _ids(manifest)[3]]
    assert reads == []


def test_two_writers_of_one_clip_do_not_collide(dataset, tmp_path, monkeypatch):
    rows, _ = dataset
    rows.append(_vctk_row("p1", 1))
    manifest = clips.build_manifest("vctk", 1, 3, tmp_path / "first")
    savez = np.savez

    def a_second_writer_finishes_first(out, **arrays):
        monkeypatch.setattr(np, "savez", savez)
        savez(out, **arrays)
        list(clips.load_clips(manifest, [0], tmp_path / "second"))

    monkeypatch.setattr(np, "savez", a_second_writer_finishes_first)
    (clip,) = clips.load_clips(manifest, [0], tmp_path / "second")
    np.testing.assert_array_equal(clip.clean, rows[0]["audio"])


def test_a_part_gives_the_audio_of_the_full_run(dataset, tmp_path):
    rows, _ = dataset
    rows += [_vctk_row(f"p{s}", 1) for s in range(1, 7)]
    manifest = clips.build_manifest("vctk", 6, 3, tmp_path / "made")
    full = {c.position: mix.degrade("restore", c, 3)[0]
            for c in clips.load_clips(manifest, clips.select(6), tmp_path / "full")}
    part = list(clips.load_clips(manifest, clips.select(6, part=(2, 3)), tmp_path / "part"))
    assert [c.position for c in part] == [1, 4]
    for clip in part:
        np.testing.assert_array_equal(mix.degrade("restore", clip, 3)[0], full[clip.position])


def test_an_id_that_differs_from_the_manifest_stops_the_run(dataset, tmp_path):
    rows, _ = dataset
    rows.append(_vctk_row("p1", 1))
    manifest = clips.build_manifest("vctk", 1, 3, tmp_path / "made")
    rows[0] = _vctk_row("p1", 2)
    with pytest.raises(ValueError, match="'p1_002_mic1' where the manifest names 'p1_001_mic1'"):
        list(clips.load_clips(manifest, [0], tmp_path / "other"))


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
