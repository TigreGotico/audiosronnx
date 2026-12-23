"""Docs tables from fake result files, and the floor of the published rows."""
import json
import subprocess

import pytest

from benchmarks import clips, render, results, run, score

OLD = "_**Provisional — full run pending.**_ old table"
MANIFEST = {"set": "voicebank", "clips": []}


def _write(published, engine, values, condition="noisy", name=None, errors=None, delay=0.0, correlation=0.9,
           **changed):
    header = {"engine": engine, "condition": condition, "set": "voicebank", "dataset": "d/s",
              "revision": "0123456789abcdef", "seed": 1234, "threads": 4, "manifest_sha256": clips.manifest_sha256(MANIFEST),
              "clips": len(values), "license": None if engine == "input" else "MIT",
              "model_bytes": None if engine == "input" else 2_500_000,
              "versions": {"audiosronnx": "9.9", "speechonnxmetrics": "1", "numpy": "2.0"},
              "commit": "abcdef0123456789", "code_sha256": "h",
              **changed}
    rows = [{"n": i, "id": f"c{i}", "cpu": "cpu A", "audio_s": 2.0, "proc_s": 1.0 + 2 * (i % 2), "load_s": 0.5,
             "peak_mb": 100.0 + i, "delay_ms": delay, "correlation": correlation,
             "scores": {**dict.fromkeys(score.keys(condition), 1.0), "dnsmos.ovrl": v},
             "errors": {} if v is not None else {"dnsmos.ovrl": (errors or "no\nmodel")}}
            for i, v in enumerate(values)]
    results.write(published / condition / f"{name or engine}.jsonl", header, rows)


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "voicebank.json").write_text(json.dumps(MANIFEST))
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
    render.render_all(published, repo, repo)
    row = _rows((repo / "docs" / "denoising.md").read_text(), "gtcrn")[0]
    # every pair differs by 2.5, so every resample does. Real-time factors 1/2 and 3/2, median 1.
    assert row == ("| gtcrn | +2.500 [+2.500, +2.500] | 3.500 | 20 | 20 | 0 | 0.00 | 1.000 | cpu A | 4 "
                   "| 0.50 | 119 | 2.5 MB | MIT |")


def test_fewer_than_20_pairs_give_no_interval(repo, tmp_path):
    published = tmp_path / "published"
    _write(published, "input", [1.0] * 19)
    _write(published, "gtcrn", [3.5] * 19)
    render.render_all(published, repo, repo)
    text = (repo / "docs" / "denoising.md").read_text()
    assert _rows(text, "gtcrn")[0].startswith("| gtcrn | +2.500 | 3.500 | 19 |")
    assert "Fewer than 20 pairs: no interval, so the order can be chance." in text


@pytest.mark.parametrize("missing, said", [(10, False), (15, True)])
def test_two_engines_with_few_common_pairs_are_called_chance(repo, tmp_path, missing, said):
    # each engine has 30 of 40 clips against the input, and 40 - 2 * missing in common
    published = tmp_path / "published"
    _write(published, "input", [1.0] * 40)
    _write(published, "gtcrn", [3.0] * (40 - missing) + [None] * missing)
    _write(published, "cmgan", [None] * missing + [2.0] * (40 - missing))
    render.render_all(published, repo, repo)
    assert ("so the order can be chance" in (repo / "docs" / "denoising.md").read_text()) is said


def test_a_table_takes_whole_runs_of_the_same_kind_only(repo, tmp_path, capsys):
    published = tmp_path / "published"
    _write(published, "input", [1.0, 1.0])
    _write(published, "gtcrn", [3.0, 3.0])
    _write(published, "cmgan", [3.0], clips=2)
    _write(published, "frcrn", [3.0, 3.0], threads=2)
    _write(published, "mpsenet", [3.0, 3.0], versions={"speechonnxmetrics": "2"})
    _write(published, "lavasr", [3.0, 3.0], manifest_sha256="x")
    _write(published, "novasr", [3.0, 3.0], name="novasr.part1of2")
    _write(published, "inworld", [9.0, 9.0], commit="abc-dirty")
    _write(published, "apbwe", [9.0, 9.0], code_sha256="other")
    _write(published, "mossformer2", [9.0, 9.0], versions={"speechonnxmetrics": "1", "numpy": "1.0"})
    render.render_all(published, repo, repo)
    text = (repo / "docs" / "denoising.md").read_text()
    assert [line.split("|")[1].strip() for line in text.splitlines() if "| cpu A |" in line] == ["gtcrn"]
    said = capsys.readouterr().out
    for line in ("noisy/cmgan.jsonl: left out, 1 of 2 clips",
                 "noisy/frcrn.jsonl: left out, another thread count",
                 "noisy/mpsenet.jsonl: left out, another speechonnxmetrics version",
                 "noisy/lavasr.jsonl: left out, not the run of the committed manifest",
                 "noisy/novasr.part1of2.jsonl: left out, a part of a split run",
                 "noisy/inworld.jsonl: left out, made from a changed tree",
                 "noisy/apbwe.jsonl: left out, other scoring code",
                 "noisy/mossformer2.jsonl: left out, another NumPy version"):
        assert line in said


def test_a_file_named_for_another_engine_is_an_error(repo, tmp_path):
    _write(tmp_path, "input", [1.0])
    _write(tmp_path, "gtcrn", [3.0], name="cmgan")
    with pytest.raises(ValueError, match="cmgan.jsonl holds the run of gtcrn"):
        render.render_all(tmp_path, repo, repo)


def test_an_engine_above_1_ms_of_delay_is_marked(repo, tmp_path):
    published = tmp_path / "published"
    _write(published, "input", [1.0])
    _write(published, "gtcrn", [3.0], delay=10.0)
    _write(published, "cmgan", [3.0], delay=0.5)
    render.render_all(published, repo, repo)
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
    assert render.render_all(published, repo, repo) == [repo / "docs" / "denoising.md"]
    first = (repo / "docs" / "denoising.md").read_bytes()
    assert render.render_all(published, repo, repo) == []
    assert (repo / "docs" / "denoising.md").read_bytes() == first


def test_a_block_without_results_is_left_alone_and_named(repo, tmp_path, capsys):
    published = tmp_path / "published"
    _write(published, "input", [1.0])
    _write(published, "gtcrn", [3.0])
    _write(published, "lavasr", [3.0], condition="sr8k")  # no baseline
    render.render_all(published, repo, repo)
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
    render.render_all(published, repo, repo)
    text = (repo / "docs" / "denoising.md").read_text()
    order = [line.split("|")[1].strip() for line in text.splitlines() if "| cpu A |" in line]
    assert order == ["gtcrn", "cmgan", "frcrn"]
    assert "| mpsenet |" not in text


def test_a_failed_clip_is_counted_with_its_reason(repo, tmp_path):
    published = tmp_path / "published"
    _write(published, "input", [1.0, 1.0])
    _write(published, "gtcrn", [3.0, None])
    render.render_all(published, repo, repo)
    text = (repo / "docs" / "denoising.md").read_text()
    assert "| 3.000 | 1 | 1 | 1 |" in _rows(text, "gtcrn")[0]  # mean, pairs, scored, failed
    assert "- gtcrn, DNSMOS OVRL, 1 of 2 clips: no model" in text


def test_an_engine_that_is_not_apart_from_the_first_is_marked(repo, tmp_path):
    published = tmp_path / "published"
    _write(published, "input", [1.0] * 20)
    _write(published, "gtcrn", [3.0] * 20)
    _write(published, "cmgan", [2.0] * 11 + [4.0] * 9)  # 0.1 below gtcrn, with a wide spread
    _write(published, "frcrn", [2.0] * 20)  # 1.0 below on every clip
    render.render_all(published, repo, repo)
    text = (repo / "docs" / "denoising.md").read_text()
    main = [line.split("|")[1].strip() for line in text.splitlines() if "| cpu A |" in line]
    assert main == ["gtcrn", "cmgan †", "frcrn"]
    assert "† No difference from `gtcrn`, the first engine, is shown" in text


def test_the_engines_with_no_result_are_named_under_the_table(repo, tmp_path):
    published = tmp_path / "published"
    _write(published, "input", [1.0])
    _write(published, "gtcrn", [3.0])
    (published / "noisy" / "frcrn.error").write_text("OSError: no weights\n")
    render.render_all(published, repo, repo)
    text = (repo / "docs" / "denoising.md").read_text()
    missing = next(line for line in text.splitlines() if line.startswith("No result for this condition:"))
    assert "`cmgan`" in missing and "`frcrn`" in missing and "`dpdfnet-48k`" in missing
    assert "`gtcrn`" not in missing and "`lavasr`" not in missing  # lavasr is a bandwidth extension engine
    assert "- `frcrn` does not load: OSError: no weights" in text


def test_a_file_in_the_folder_of_another_condition_is_an_error(repo, tmp_path):
    published = tmp_path / "published"
    _write(published, "input", [1.0])
    (published / "snr0").mkdir()
    (published / "noisy" / "input.jsonl").rename(published / "snr0" / "input.jsonl")
    with pytest.raises(ValueError, match="holds a run of the condition noisy"):
        render.render_all(published, repo, repo)


def test_each_floor_track_names_a_score_of_its_condition():
    floors = json.loads((render.BENCH_DIR / "floors.json").read_text())
    assert len(floors["tracks"]) == 3
    for track in floors["tracks"]:
        assert track["key"] in score.keys(track["condition"])
        assert track["engine"] in run.engines_for(track["condition"])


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


def test_an_engine_with_failed_clips_does_not_rank_first(repo, tmp_path):
    published = tmp_path / "published"
    _write(published, "input", [1.0, 1.0])
    _write(published, "gtcrn", [9.0, None])  # the best mean, on one clip of two
    _write(published, "cmgan", [2.0, 2.0])
    render.render_all(published, repo, repo)
    text = (repo / "docs" / "denoising.md").read_text()
    assert [line.split("|")[1].strip() for line in text.splitlines() if "| cpu A |" in line] == ["cmgan", "gtcrn"]
    assert "Engines with failed clips come after" in text


def test_a_low_correlation_gives_no_delay(repo, tmp_path):
    published = tmp_path / "published"
    _write(published, "input", [1.0])
    _write(published, "gtcrn", [3.0], delay=210.0, correlation=0.05)
    render.render_all(published, repo, repo)
    text = (repo / "docs" / "denoising.md").read_text()
    assert "| 0 | — |" in _rows(text, "gtcrn")[0] and "above 1 ms" not in text


def test_compare_says_no_difference_and_takes_the_means_over_the_pairs(tmp_path, capsys):
    _write(tmp_path, "gtcrn", [2.0] * 10 + [4.0] * 10 + [100.0])
    _write(tmp_path, "cmgan", [3.0] * 20 + [None])
    paths = [str(tmp_path / "noisy" / f"{e}.jsonl") for e in ("gtcrn", "cmgan")]
    results.main(["compare", *paths])
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if ln.startswith("| dnsmos.ovrl |"))
    assert line.startswith("| dnsmos.ovrl | 3.000 | 3.000 | +0.000 [") and line.endswith("| 20 | no difference shown |")
    _write(tmp_path, "cmgan", [3.0] * 21, condition="sr8k")
    _write(tmp_path, "gtcrn", [3.0] * 21, condition="sr8k")
    results.main(["compare", *(p.replace("noisy", "sr8k") for p in paths)])
    assert "| lsd ↓ |" in capsys.readouterr().out


@pytest.mark.parametrize("changed, reason", [({"clips": 3}, "2 of 3 clips"), ({"threads": 2}, "another thread count"),
                                             ({"commit": "a-dirty"}, "changed tree")])
def test_compare_refuses_what_a_table_refuses(tmp_path, changed, reason):
    _write(tmp_path, "gtcrn", [3.0, 3.0])
    _write(tmp_path, "cmgan", [3.0, 3.0], **changed)
    with pytest.raises(SystemExit, match=reason):
        results.compare(tmp_path / "noisy" / "gtcrn.jsonl", tmp_path / "noisy" / "cmgan.jsonl")


def test_the_command_takes_other_folders(repo, tmp_path):
    published = tmp_path / "published"
    _write(published, "input", [1.0])
    _write(published, "gtcrn", [3.0])
    render.main(["--results", str(published), "--repo", str(repo), "--manifests", str(repo)])
    assert "| gtcrn |" in (repo / "docs" / "denoising.md").read_text()


def test_a_manifest_that_is_not_committed_is_refused(monkeypatch, tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True,
                       capture_output=True)

    manifests = tmp_path / "benchmarks" / "manifests"
    manifests.mkdir(parents=True)
    monkeypatch.setattr(render, "BENCH_DIR", tmp_path / "benchmarks")
    git("init")
    (manifests / "voicebank.json").write_text(json.dumps(MANIFEST))
    with pytest.raises(SystemExit, match="not committed"):
        render.render_all(tmp_path / "published", tmp_path, manifests)
    git("add", ".")
    git("commit", "-m", "m")
    assert render.render_all(tmp_path / "published", tmp_path, manifests) == []
    (manifests / "voicebank.json").write_text(json.dumps({**MANIFEST, "seed": 2}))
    with pytest.raises(SystemExit, match="voicebank.json"):
        render.render_all(tmp_path / "published", tmp_path, manifests)
