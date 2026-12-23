"""Docs tables from fake result files, and the floor of the published rows."""
import pytest

from benchmarks import render, results, score

OLD = "_**Provisional — full run pending.**_ old table"


def _write(published, engine, values, condition="noisy", name=None, errors=None):
    header = {"engine": engine, "condition": condition, "set": "voicebank", "dataset": "d/s",
              "revision": "0123456789abcdef", "seed": 1234, "threads": 4, "manifest_sha256": "h",
              "license": None if engine == "input" else "MIT",
              "model_bytes": None if engine == "input" else 2_500_000,
              "versions": {"audiosronnx": "9.9"}, "commit": "abcdef0123456789"}
    rows = [{"n": i, "id": f"c{i}", "cpu": "cpu A", "audio_s": 2.0, "proc_s": 1.0 + 2 * i, "load_s": 0.5,
             "peak_mb": 100.0 + i, "scores": {**dict.fromkeys(score.keys(condition), 1.0), "dnsmos.ovrl": v},
             "errors": {} if v is not None else {"dnsmos.ovrl": (errors or "no\nmodel")}}
            for i, v in enumerate(values)]
    results.write(published / condition / f"{name or engine}.jsonl", header, rows)


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "docs").mkdir()
    for marker, document, _ in render.SECTIONS:
        with (tmp_path / document).open("a", encoding="utf-8") as out:
            out.write(f"before\n<!-- {marker}:start -->\n{OLD}\n<!-- {marker}:end -->\nafter\n")
    return tmp_path


def _rows(text, engine):
    return [line for line in text.splitlines() if line.startswith(f"| {engine} |")]


def test_a_table_gives_the_paired_difference_and_the_speed(repo, tmp_path):
    published = tmp_path / "published"
    _write(published, "input", [1.0, 2.0])
    _write(published, "gtcrn", [3.0, 5.0])
    render.render_all(published, repo)
    row = _rows((repo / "docs" / "denoising.md").read_text(), "gtcrn")[0]
    # pair differences 2 and 3: the resample means are 2, 2.5 and 3, so the interval is [2, 3].
    # Real-time factors 1/2 and 3/2, median 1.
    assert row == ("| gtcrn | +2.500 [+2.000, +3.000] | 4.000 | 2 | 2 | 0 | 1.000 | cpu A | 4 | 0.50 "
                   "| 101 | 2.5 MB | MIT |")


def test_a_second_run_changes_nothing(repo, tmp_path):
    published = tmp_path / "published"
    _write(published, "input", [1.0, 2.0])
    _write(published, "gtcrn", [3.0, 5.0])
    assert render.render_all(published, repo) == [repo / "docs" / "denoising.md"]
    first = (repo / "docs" / "denoising.md").read_bytes()
    assert render.render_all(published, repo) == []
    assert (repo / "docs" / "denoising.md").read_bytes() == first


def test_a_block_without_results_is_left_alone_and_named(repo, tmp_path, capsys):
    published = tmp_path / "published"
    _write(published, "input", [1.0])
    _write(published, "gtcrn", [3.0])
    _write(published, "lavasr", [3.0], condition="sr8k")  # no baseline
    render.render_all(published, repo)
    assert OLD in (repo / "docs" / "engines.md").read_text()
    assert OLD not in (repo / "docs" / "denoising.md").read_text().split("benchmark:enhance:start")[0]
    said = capsys.readouterr().out
    assert "benchmark:sr: no input.jsonl for sr8k" in said
    assert "benchmark:sr: table in docs/engines.md left as it is" in said
    assert "benchmark:denoise: no input.jsonl for snr0" in said


def test_engines_sort_by_the_difference_and_parts_are_not_read(repo, tmp_path):
    published = tmp_path / "published"
    _write(published, "input", [1.0, 1.0])
    _write(published, "cmgan", [2.0, 2.0])
    _write(published, "gtcrn", [3.0, 3.0])
    _write(published, "frcrn", [None, None])
    _write(published, "mpsenet", [9.0, 9.0], name="mpsenet.part1of2")
    render.render_all(published, repo)
    text = (repo / "docs" / "denoising.md").read_text()
    order = [line.split("|")[1].strip() for line in text.splitlines() if "| cpu A |" in line]
    assert order == ["gtcrn", "cmgan", "frcrn"]
    assert "mpsenet" not in text


def test_a_failed_clip_is_counted_with_its_reason(repo, tmp_path):
    published = tmp_path / "published"
    _write(published, "input", [1.0, 1.0])
    _write(published, "gtcrn", [3.0, None])
    render.render_all(published, repo)
    text = (repo / "docs" / "denoising.md").read_text()
    assert "| 3.000 | 1 | 1 | 1 |" in _rows(text, "gtcrn")[0]
    assert "- gtcrn, DNSMOS OVRL, 1 of 2 clips: no model" in text


def test_there_is_no_floor_while_nothing_is_published(tmp_path):
    assert results.published_floor(tmp_path, "noisy", "gtcrn", "dnsmos.ovrl") is None


def test_a_published_engine_that_loses_its_row_is_an_error(tmp_path):
    _write(tmp_path, "gtcrn", [3.0, None])
    header, floor = results.published_floor(tmp_path, "noisy", "gtcrn", "dnsmos.ovrl")
    assert (header["threads"], floor) == (4, {"c0": 3.0})
    with pytest.raises(FileNotFoundError, match="dpdfnet"):
        results.published_floor(tmp_path, "noisy", "dpdfnet", "dnsmos.ovrl")
    _write(tmp_path, "dpdfnet", [None])
    with pytest.raises(ValueError, match="no score"):
        results.published_floor(tmp_path, "noisy", "dpdfnet", "dnsmos.ovrl")
