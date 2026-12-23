"""Docs tables from fake result files, and the floor of the published rows."""
import pytest

from benchmarks import render, results, score

OLD = "_**Provisional — full run pending.**_ old table"


def _write(published, engine, values, condition="noisy", name=None, errors=None, delay=0.0, **changed):
    header = {"engine": engine, "condition": condition, "set": "voicebank", "dataset": "d/s",
              "revision": "0123456789abcdef", "seed": 1234, "threads": 4, "manifest_sha256": "h",
              "clips": len(values), "license": None if engine == "input" else "MIT",
              "model_bytes": None if engine == "input" else 2_500_000,
              "versions": {"audiosronnx": "9.9", "speechonnxmetrics": "1"}, "commit": "abcdef0123456789",
              **changed}
    rows = [{"n": i, "id": f"c{i}", "cpu": "cpu A", "audio_s": 2.0, "proc_s": 1.0 + 2 * (i % 2), "load_s": 0.5,
             "peak_mb": 100.0 + i, "delay_ms": delay,
             "scores": {**dict.fromkeys(score.keys(condition), 1.0), "dnsmos.ovrl": v},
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
    _write(published, "input", [1.0] * 20)
    _write(published, "gtcrn", [3.5] * 20)
    render.render_all(published, repo)
    row = _rows((repo / "docs" / "denoising.md").read_text(), "gtcrn")[0]
    # every pair differs by 2.5, so every resample does. Real-time factors 1/2 and 3/2, median 1.
    assert row == ("| gtcrn | +2.500 [+2.500, +2.500] | 3.500 | 20 | 20 | 0 | 0.00 | 1.000 | cpu A | 4 "
                   "| 0.50 | 119 | 2.5 MB | MIT |")


def test_fewer_than_20_pairs_give_no_interval(repo, tmp_path):
    published = tmp_path / "published"
    _write(published, "input", [1.0] * 19)
    _write(published, "gtcrn", [3.5] * 19)
    render.render_all(published, repo)
    assert _rows((repo / "docs" / "denoising.md").read_text(), "gtcrn")[0].startswith("| gtcrn | +2.500 | 3.500 | 19 |")


def test_a_table_takes_whole_runs_of_the_same_kind_only(repo, tmp_path, capsys):
    published = tmp_path / "published"
    _write(published, "input", [1.0, 1.0])
    _write(published, "gtcrn", [3.0, 3.0])
    _write(published, "cmgan", [3.0], clips=2)
    _write(published, "frcrn", [3.0, 3.0], threads=2)
    _write(published, "mpsenet", [3.0, 3.0], versions={"speechonnxmetrics": "2"})
    _write(published, "lavasr", [3.0, 3.0], manifest_sha256="x")
    _write(published, "novasr", [3.0, 3.0], name="novasr.part1of2")
    render.render_all(published, repo)
    text = (repo / "docs" / "denoising.md").read_text()
    assert [line.split("|")[1].strip() for line in text.splitlines() if "| cpu A |" in line] == ["gtcrn"]
    said = capsys.readouterr().out
    for line in ("noisy/cmgan.jsonl: left out, 1 of 2 clips",
                 "noisy/frcrn.jsonl: left out, another thread count than input",
                 "noisy/mpsenet.jsonl: left out, another speechonnxmetrics version than input",
                 "noisy/lavasr.jsonl: left out, another manifest than input",
                 "noisy/novasr.part1of2.jsonl: left out, a part of a split run"):
        assert line in said


def test_a_file_named_for_another_engine_is_an_error(repo, tmp_path):
    _write(tmp_path, "input", [1.0])
    _write(tmp_path, "gtcrn", [3.0], name="cmgan")
    with pytest.raises(ValueError, match="cmgan.jsonl holds the run of gtcrn"):
        render.render_all(tmp_path, repo)


def test_an_engine_above_1_ms_of_delay_is_marked(repo, tmp_path):
    published = tmp_path / "published"
    _write(published, "input", [1.0])
    _write(published, "gtcrn", [3.0], delay=10.0)
    _write(published, "cmgan", [3.0], delay=0.5)
    render.render_all(published, repo)
    text = (repo / "docs" / "denoising.md").read_text()
    assert "| 10.00 \\* |" in _rows(text, "gtcrn")[0] and "| 0.50 |" in _rows(text, "cmgan")[0]
    assert "median delay is above 1 ms" in text


def test_two_engines_are_compared_clip_by_clip(tmp_path, capsys):
    _write(tmp_path, "gtcrn", [3.5] * 20)
    _write(tmp_path, "cmgan", [3.0] * 20)
    results.main(["compare", str(tmp_path / "noisy" / "gtcrn.jsonl"), str(tmp_path / "noisy" / "cmgan.jsonl")])
    assert "| dnsmos.ovrl | 3.500 | 3.000 | +0.500 [+0.500, +0.500] | 20 |" in capsys.readouterr().out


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
    assert "| 3.000 | 1 | 1 | 1 |" in _rows(text, "gtcrn")[0]  # mean, pairs, scored, failed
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
