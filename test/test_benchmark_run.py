"""One engine run, resume, parts, merge and statistics, with a fake engine and no network."""
import json
import shutil
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from benchmarks import clips, mix, results, run, score

SR = 16000
MANIFEST = {"set": "voicebank", "dataset": "d", "revision": "r", "seed": 3,
            "clips": [{"id": f"p1_{i:03d}"} for i in range(7)]}
ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def manifests(tmp_path):
    (tmp_path / "voicebank.json").write_text(json.dumps(MANIFEST))
    return tmp_path


def _clips(manifest, positions, cache_dir):
    for p in positions:
        clean = (0.1 * np.random.default_rng(p).standard_normal(SR)).astype(np.float32)
        yield clips.Clip(p, manifest["clips"][p]["id"], SR, clean, noisy=clean * 1.1)


@pytest.fixture
def bench(monkeypatch, tmp_path):
    """Run a fake engine. Its calls on clips are counted, and time and memory are fixed."""
    calls = []
    failing = set()

    def load(engine, condition, threads):
        def call(audio, sr):
            calls.append(len(audio))
            if len(calls) - 1 in failing:
                raise RuntimeError("boom")
            return [audio], sr

        return call

    monkeypatch.setattr(run, "load_manifest", lambda name, folder: MANIFEST)
    monkeypatch.setattr(run, "load_clips", _clips)
    monkeypatch.setattr(run, "_load", load)
    monkeypatch.setattr(run, "_versions", lambda: {"audiosronnx": "1"})
    monkeypatch.setattr(run, "_commit", lambda: "abc")
    monkeypatch.setattr(run, "_cpu_name", lambda: "cpu A")

    def go(out, engine="gtcrn", **kwargs):
        ticks = iter(range(10000))
        kwargs.setdefault("scorer", lambda condition, outputs, *a: ({"m": float(outputs[0][0])}, {}, {}))
        return run.run(engine, "noisy", out, clock=lambda: next(ticks) / 2, peak_mb=lambda: 100.0, **kwargs)

    go.calls, go.failing = calls, failing
    return go


def test_a_run_writes_a_header_and_the_clips_in_order(bench, tmp_path):
    header, rows = results.read(bench(tmp_path))
    assert (header["engine"], header["condition"], header["threads"]) == ("gtcrn", "noisy", 4)
    assert [r["id"] for r in rows] == [c["id"] for c in MANIFEST["clips"]]
    assert rows[0]["proc_s"] == 0.5 and rows[0]["load_s"] == 0.5 and rows[0]["cpu"] == "cpu A"


def test_load_s_holds_the_build_and_the_sessions_only(bench, monkeypatch, tmp_path):
    import onnxruntime

    now, loads = [0.0], []
    monkeypatch.setattr(onnxruntime, "InferenceSession", lambda path: now.__setitem__(0, now[0] + 3.0))

    def load(engine, condition, threads):
        now[0] += 2.0 if loads else 100.0  # only the first load downloads
        loads.append(engine)
        sessions = []

        def call(audio, sr):
            if not sessions:
                sessions.append(onnxruntime.InferenceSession("graph"))
            now[0] += 7.0
            return [audio], sr

        return call

    monkeypatch.setattr(run, "_load", load)
    path = run.run("gtcrn", "noisy", tmp_path, clock=lambda: now[0], peak_mb=lambda: 1.0,
                   scorer=lambda *a: ({"m": 0.0}, {}, {}))
    _, rows = results.read(path)
    assert (rows[0]["load_s"], rows[0]["proc_s"]) == (5.0, 7.0)


def test_the_caches_are_filled_before_the_engine_is_built(bench, monkeypatch, tmp_path):
    order = []
    monkeypatch.setattr(run, "_load", lambda *a: order.append("load") or (lambda audio, sr: ([audio], sr)))
    bench(tmp_path, limit=2, first_load=lambda engine, condition, threads, manifest, positions, cache:
          order.append(positions))
    assert order == [[0, 1], "load"]


def test_a_row_name_loads_the_engine_as_users_get_it(monkeypatch):
    asked = []

    class Model:
        def denoise(self, audio, sr):
            return audio, sr

    monkeypatch.setitem(run._LOADERS, "denoise",
                        (lambda alias, **kwargs: asked.append((alias, kwargs)) or Model(), "denoise"))
    run._load("dpdfnet", "noisy", 2)
    run._load("dpdfnet-48k", "noisy", 2)
    assert asked == [("dpdfnet", {"num_threads": 2}),
                     ("dpdfnet", {"num_threads": 2, "model": "dpdfnet2_48khz"})]


def test_retry_failed_scores_only_the_failed_clips_again(bench, tmp_path):
    bench.failing.add(3)
    path = bench(tmp_path)
    bench.failing.clear()
    bench.calls.clear()
    _, rows = results.read(bench(tmp_path))
    assert [r["id"] for r in rows if r["errors"]] == ["p1_001"]  # a plain resume keeps it
    bench.calls.clear()
    _, rows = results.read(bench(tmp_path, retry_failed=True))
    assert not [r for r in rows if r["errors"]] and len(rows) == 7
    assert len(bench.calls) == 3  # two warm-ups and the one clip


def test_the_commit_says_when_the_code_differs_from_it(monkeypatch, tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True,
                       capture_output=True)

    (tmp_path / "benchmarks").mkdir()
    (tmp_path / "code.py").write_text("a = 1\n")
    git("init")
    git("add", "code.py")
    git("commit", "-m", "c")
    monkeypatch.setattr(run, "BENCH_DIR", tmp_path / "benchmarks")
    (tmp_path / "benchmarks" / "results").mkdir()
    (tmp_path / "benchmarks" / "results" / "a.jsonl").write_text("{}\n")
    assert not run._commit().endswith("-dirty")
    (tmp_path / "code.py").write_text("a = 2\n")
    assert run._commit().endswith("-dirty")


@pytest.mark.skipif(shutil.which("git") is None or not Path("/proc/self/task").is_dir(), reason="needs Linux")
def test_the_pin_holds_the_blas_pool_of_numpy():
    code = ("import os, runpy, sys\n"
            "sys.argv = ['run', '--threads', '1', '--help']\n"
            "try:\n    runpy.run_module('benchmarks.run', run_name='__main__')\n"
            "except SystemExit:\n    pass\n"
            "print(len(os.listdir('/proc/self/task')), len(os.sched_getaffinity(0)))")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, capture_output=True, text=True)
    assert done.stdout.split()[-2:] == ["1", "1"]


def test_a_cut_last_line_is_scored_again(bench, tmp_path):
    full = bench(tmp_path / "full").read_bytes()
    path = bench(tmp_path / "cut")
    lines = full.splitlines(keepends=True)
    path.write_bytes(b"".join(lines[:4]) + lines[4][:20])
    bench.calls.clear()
    assert bench(tmp_path / "cut").read_bytes() == full
    # two warm-up calls and the four clips that the file did not hold
    assert len(bench.calls) == 6


def test_a_run_does_not_resume_another_run(bench, tmp_path):
    bench(tmp_path)
    with pytest.raises(SystemExit, match="threads differ"):
        bench(tmp_path, threads=2)


def test_merged_parts_are_the_file_of_one_run(bench, manifests, tmp_path):
    full = bench(tmp_path / "full").read_bytes()
    parts = [bench(tmp_path / "split", part=(i, 3)) for i in (3, 1, 2)]
    assert [p.name for p in parts] == [f"gtcrn.part{i}of3.jsonl" for i in (3, 1, 2)]
    results.merge(tmp_path / "merged.jsonl", parts, manifests)
    assert (tmp_path / "merged.jsonl").read_bytes() == full


def test_a_merge_names_the_clips_that_no_part_holds(bench, manifests, tmp_path):
    parts = [bench(tmp_path, part=(1, 3)), bench(tmp_path, part=(3, 3))]
    with pytest.raises(SystemExit, match="lack 2 clips: p1_001, p1_004"):
        results.merge(tmp_path / "merged.jsonl", parts, manifests)
    short = [bench(tmp_path / "short", limit=4, part=(i, 2)) for i in (1, 2)]
    results.merge(tmp_path / "merged.jsonl", short, manifests, limit=4)
    assert len(results.read(tmp_path / "merged.jsonl")[1]) == 4


def test_parts_of_different_runs_do_not_merge(bench, tmp_path):
    parts = [bench(tmp_path, part=(1, 2)), bench(tmp_path, part=(2, 2), threads=2)]
    with pytest.raises(SystemExit, match="headers differ"):
        results.merge(tmp_path / "merged.jsonl", parts)


def test_a_failed_clip_stays_in_the_file_with_its_reason(bench, tmp_path):
    bench.failing.add(3)  # calls 0 and 1 are warm-ups
    _, rows = results.read(bench(tmp_path))
    bad = [r for r in rows if r["errors"]]
    assert [r["id"] for r in bad] == ["p1_001"]
    assert bad[0]["proc_s"] is None and set(bad[0]["scores"].values()) == {None}
    assert bad[0]["errors"]["si_sdr"] == "engine: RuntimeError: boom"
    assert len(rows) == 7


def test_an_engine_refuses_a_condition_of_another_kind(bench, tmp_path):
    with pytest.raises(SystemExit, match="gtcrn is a denoise engine"):
        run.run("gtcrn", "sr8k", tmp_path)


def _result(values, cpus=None, errors=None):
    header = {"condition": "noisy", "manifest_sha256": "h", "versions": {"speechonnxmetrics": "1"}}
    rows = [{"id": str(i), "cpu": (cpus or ["A"] * len(values))[i], "audio_s": 2.0, "proc_s": 1.0 + i,
             "load_s": 0.5, "peak_mb": 10.0 * i, "scores": {"m": v},
             "errors": {} if v is not None else {"m": "boom"}} for i, v in enumerate(values)]
    return header, rows


def test_the_difference_to_the_input_is_paired_clip_by_clip(monkeypatch):
    monkeypatch.setattr(results, "MIN_PAIRS", 2)
    entry = results.summarize(_result([3.0, None, 5.0, 4.0]), _result([1.0, 2.0, None, 3.0]))["m"]
    assert (entry["n"], entry["mean"]) == (3, 4.0)
    assert (entry["pairs"], entry["unpaired"], entry["diff"]) == (2, 2, 1.5)
    assert entry["failed"] == {"boom": 1}
    assert 1.0 <= entry["diff_low"] <= entry["diff_high"] <= 2.0


def test_a_baseline_of_other_clips_is_refused():
    other = ({"condition": "noisy", "manifest_sha256": "x"}, [])
    with pytest.raises(ValueError, match="manifest_sha256"):
        results.summarize(_result([1.0]), other)


def test_the_interval_is_seeded_and_holds_the_mean():
    mean, low, high = results.bootstrap([1.0, 2.0, 3.0, 4.0, 5.0])
    assert (mean, low, high) == results.bootstrap([1.0, 2.0, 3.0, 4.0, 5.0])
    assert 1.0 < low < mean == 3.0 < high < 5.0
    assert results.bootstrap([2.0, 2.0]) == (2.0, 2.0, 2.0)


def test_speed_uses_the_rows_of_one_cpu():
    _, rows = _result([1.0, 1.0, 1.0], cpus=["B", "A", "A"])
    assert results.speed(rows) == {"cpu": "A", "clips": 2, "rtf": 1.25, "load_s": 0.5, "peak_mb": 20.0}


@pytest.fixture
def metrics(monkeypatch):
    """Stand in for speechonnxmetrics: every metric is minus the mean squared error."""
    failing = {}

    def score_batch(audios, names, refs=None, sr=None):
        row, errors = {}, {}
        for name in names:
            value = -float(np.mean((audios[0] - refs[0]) ** 2)) if refs else 3.0
            if name in failing:
                row[name], errors[name] = None, failing[name]
            elif name == "dnsmos":
                row.update({f"dnsmos.{head}": value for head in ("ovrl", "sig", "bak")})
            elif name == "sigmos":
                row.update({f"sigmos.{head}": value for head in ("col", "disc", "loud", "noise", "reverb", "sig",
                                                                "ovrl")})
            else:
                row[name] = value
        if errors:
            row["_errors"] = errors
        return [row]

    fake = types.ModuleType("speechonnxmetrics")
    fake.score_batch = score_batch
    speaker = types.ModuleType("speechonnxmetrics.speaker")
    speaker.speaker_similarity = lambda *a, **k: 0.9
    monkeypatch.setitem(sys.modules, "speechonnxmetrics", fake)
    monkeypatch.setitem(sys.modules, "speechonnxmetrics.speaker", speaker)
    return failing


def test_each_failed_metric_keeps_its_reason_and_the_others_their_scores(metrics):
    metrics.update(dnsmos="no model", stoi="too short")
    audio = np.zeros(SR, dtype=np.float32)
    scores, errors, facts = score.score("noisy", [audio], SR, [audio], SR, audio, SR)
    assert sorted(scores) == sorted(score.keys("noisy"))
    assert errors == {"dnsmos.ovrl": "no model", "dnsmos.sig": "no model", "dnsmos.bak": "no model",
                      "stoi": "too short"}
    assert scores["estoi"] == 0.0 and scores["speaker_similarity"] == 0.9 and facts["delay_ms"] is None  # silence


def test_separation_takes_the_best_order_of_the_outputs(metrics):
    first, second = (np.random.default_rng(i).standard_normal(SR).astype(np.float32) * 0.1 for i in (1, 2))
    mixture = first + second
    scores, errors, facts = score.score("sep0db", [second, first], SR, [first, second], SR, mixture, SR)
    # the outputs are the references in the other order, so both errors are zero
    expected = np.mean([np.mean((mixture - ref) ** 2) for ref in (first, second)])
    assert not errors and facts["delay_ms"] == 0.0 and facts["correlation"] == 1.0
    assert scores["si_sdri"] == pytest.approx(expected, rel=1e-5)
    assert scores["estoi"] == 0.0


def _noise(seed, seconds=1.0, rate=SR):
    return (0.1 * np.random.default_rng(seed).standard_normal(int(rate * seconds))).astype(np.float32)


def test_the_metrics_of_the_output_alone_get_it_at_its_own_rate(metrics):
    seen = {}
    fake = sys.modules["speechonnxmetrics"]
    wrapped = fake.score_batch

    def score_batch(audios, names, refs=None, sr=None):
        seen.update({name: (sr, len(audios[0])) for name in names})
        return wrapped(audios, names, refs=refs, sr=sr)

    fake.score_batch = score_batch
    output, ref = _noise(1, rate=24000), _noise(1, rate=48000)
    scores, _, _ = score.score("restore", [output], 24000, [ref], 48000, ref, 48000)
    alone, against = (24000, 24000), (16000, 16000)
    assert seen == {"sigmos": alone, "dnsmos": alone, "dnsmos_p808": alone,
                    "estoi": against, "stoi": against, "mcd": against, "log_f0_rmse": against}
    assert {"sigmos.reverb", "dnsmos_p808", "stoi", "log_f0_rmse"} <= set(scores)


def test_the_delay_of_the_output_is_measured_and_not_removed(metrics):
    ref = _noise(1)
    late = np.concatenate([np.zeros(160, np.float32), ref[:-160]])
    scores, _, facts = score.score("noisy", [late], SR, [ref], SR, ref, SR)
    assert facts["delay_ms"] == 10.0  # 160 samples at 16 kHz
    assert facts["correlation"] > 0.98
    assert scores["estoi"] < -0.01  # minus the squared error: the metric sees the late output
    assert score.score("noisy", [ref[160:]], SR, [ref[:-160]], SR, ref, SR)[2]["delay_ms"] == -10.0
    assert score.score("noisy", [_noise(2)], SR, [ref], SR, ref, SR)[2]["correlation"] < 0.1


def test_an_output_of_another_length_has_no_score(metrics):
    ref = _noise(1)  # 1 s, so the limit is 50 ms
    scores, errors, facts = score.score("noisy", [ref[:int(0.9 * SR)]], SR, [ref], SR, ref, SR)
    assert set(scores.values()) == {None} and facts["delay_ms"] is None and facts["length_ms"] == -100.0
    assert errors["si_sdr"] == "length: the output holds 0.900 s and the reference 1.000 s"
    _, errors, facts = score.score("noisy", [ref[:int(0.96 * SR)]], SR, [ref], SR, ref, SR)
    assert not errors and facts["length_ms"] == -40.0
    long = _noise(1, seconds=10.0)  # 1 % is 100 ms
    assert not score.score("noisy", [long[:int(9.92 * SR)]], SR, [long], SR, long, SR)[1]


def test_lsd_and_mel_l1_see_the_output_at_the_level_of_the_reference(metrics):
    ref = _noise(1, rate=48000)
    scores, _, _ = score.score("sr8k", [0.25 * ref], 48000, [ref], 48000, ref, 48000)
    assert scores["lsd"] == pytest.approx(0.0, abs=1e-9) and scores["mel_l1"] == pytest.approx(0.0, abs=1e-9)
    scores, _, _ = score.score("noisy", [0.25 * ref[:SR]], SR, [ref[:SR]], SR, ref[:SR], SR)
    assert scores["si_sdr"] < -0.001  # the other metrics see the output as it is


def test_the_direct_path_of_a_room_is_stronger_than_its_tail():
    impulse = np.zeros(SR, dtype=np.float32)
    impulse[0] = 1.0
    ratios = []
    for seed in range(8):
        room = mix.synthetic_reverb(np.random.default_rng(seed), impulse, SR, rt60=0.35)
        ratios.append(10 * np.log10(room[0] ** 2 / np.sum(room[1:] ** 2)))
    assert all(-0.01 <= r <= 10.01 for r in ratios) and max(ratios) - min(ratios) > 2


def test_a_retry_keeps_the_rows_in_manifest_order(bench, tmp_path):
    bench.failing.add(3)
    bench(tmp_path)
    bench.failing.clear()
    _, rows = results.read(bench(tmp_path, retry_failed=True))
    assert [r["n"] for r in rows] == list(range(7))


def test_a_first_clip_that_fails_is_a_row(bench, tmp_path):
    bench.failing.add(1)  # the warm-up of the engine process, on the first clip
    bench.failing.add(3)  # the same clip in the loop: call 2 is the noise that makes the sessions
    _, rows = results.read(bench(tmp_path))
    assert [r["id"] for r in rows if r["errors"]] == ["p1_000"] and len(rows) == 7
    assert rows[0]["delay_ms"] is None


def test_a_file_from_a_changed_tree_is_not_continued(bench, monkeypatch, tmp_path):
    monkeypatch.setattr(run, "_commit", lambda: "abc-dirty")
    bench(tmp_path, limit=2)
    with pytest.raises(SystemExit, match="changed tree"):
        bench(tmp_path, limit=2)


def test_the_correlation_limit_parts_a_late_copy_from_a_resynthesis():
    from benchmarks.render import MIN_CORRELATION

    ref = _noise(1) * np.abs(np.sin(2 * np.pi * 3 * np.arange(SR) / SR)).astype(np.float32)
    late = np.concatenate([np.zeros(160, np.float32), ref[:-160]])
    noisy = late + _noise(2) * (ref.std() / _noise(2).std()) * 10 ** (5 / 20)  # -5 dB SNR
    # the magnitudes of each frame with another phase: no waveform is kept
    frames = np.fft.rfft(ref.reshape(-1, 500), axis=1)
    phase = np.exp(2j * np.pi * np.random.default_rng(3).random(frames.shape))
    resynthesis = np.fft.irfft(np.abs(frames) * phase, 500, axis=1).ravel().astype(np.float32)
    assert score._delay_ms(noisy, ref, SR)[1] >= MIN_CORRELATION
    assert score._delay_ms(resynthesis, ref, SR)[1] < MIN_CORRELATION


def test_the_correlation_limit_keeps_the_delay_of_real_speech_in_noise():
    sf = pytest.importorskip("soundfile")
    from benchmarks.render import MIN_CORRELATION

    speech, rate = sf.read(ROOT / "test" / "resources" / "speech16k.wav", dtype="float32")
    late = np.concatenate([np.zeros(rate // 100, np.float32), speech[:-rate // 100]])
    noise = _noise(2, seconds=len(speech) / rate)
    noisy = late + noise * (speech.std() / noise.std()) * 10 ** (5 / 20)  # -5 dB SNR
    delay, correlation = score._delay_ms(noisy, speech, rate)
    assert delay == 10.0 and correlation >= MIN_CORRELATION


def test_a_weight_file_counts_once(tmp_path):
    """An engine that resolves the ``.data`` file and its graph has both files once."""
    graph, weights = tmp_path / "model.onnx", tmp_path / "model.onnx.data"
    graph.write_bytes(b"g" * 3)
    weights.write_bytes(b"w" * 5)
    probe = run._SizeProbe()
    probe.paths.update([str(graph), str(weights)])
    assert probe.total_bytes() == 8


def test_a_link_and_its_file_count_once(tmp_path):
    graph, link = tmp_path / "model.onnx", tmp_path / "link.onnx"
    graph.write_bytes(b"g" * 3)
    link.symlink_to(graph)
    probe = run._SizeProbe()
    probe.paths.update([str(graph), str(link)])
    assert probe.total_bytes() == 3


def test_a_score_that_raises_is_stored_and_the_run_goes_on(bench, tmp_path):
    seen = []

    def scorer(condition, outputs, *a):
        seen.append(condition)
        if len(seen) == 2:
            raise MemoryError("too long")
        return {"m": 1.0}, {}, {}

    _, rows = results.read(bench(tmp_path, scorer=scorer))
    assert len(rows) == 7
    assert set(rows[1]["scores"].values()) == {None}
    assert set(rows[1]["errors"].values()) == {"score: MemoryError: too long"}
    assert rows[1]["proc_s"] is not None and rows[2]["scores"] == {"m": 1.0}


def test_an_engine_that_cannot_load_leaves_its_error(bench, monkeypatch, tmp_path):
    fake = run._load

    def broken(*a):
        raise OSError("no weights")

    monkeypatch.setattr(run, "_load", broken)
    with pytest.raises(SystemExit, match="gtcrn does not load: OSError: no weights"):
        bench(tmp_path)
    assert (tmp_path / "noisy" / "gtcrn.error").read_text() == "OSError: no weights\n"
    assert not (tmp_path / "noisy" / "gtcrn.jsonl").exists()

    monkeypatch.setattr(run, "_load", fake)
    bench(tmp_path)
    assert not (tmp_path / "noisy" / "gtcrn.error").exists()


def test_one_command_runs_a_board_without_the_non_commercial_engines(monkeypatch, capsys):
    registry = {name: types.SimpleNamespace(kind=kind, license=licence) for name, kind, licence in
                [("a", "denoise", "MIT"), ("b", "enhance", "CC-BY-NC-4.0"), ("c", "enhance", "MIT"), ("d", "sr", "MIT")]}
    monkeypatch.setattr(run, "ENGINE_REGISTRY", registry)
    monkeypatch.setattr(run, "VARIANTS", {})
    jobs = []

    def process(command, **kwargs):
        job = command[command.index("--engine") + 1], command[command.index("--condition") + 1]
        jobs.append(job)
        return types.SimpleNamespace(returncode=int(job == ("a", "noisy")))

    monkeypatch.setattr(run.subprocess, "run", process)
    code = run.main(["--kind", "denoise", "enhance", "--skip-nc", "--condition", "noisy", "restore", "sr8k"])
    # denoise engines do not run under restore, and neither kind runs under sr8k
    assert jobs == [("input", "noisy"), ("a", "noisy"), ("c", "noisy"), ("input", "restore"), ("c", "restore")]
    assert code == 1 and "failed: a noisy" in capsys.readouterr().err


def _killed_at(*args):
    """A metric process that dies at the calls named in KILL_AT; the calls are counted in a file."""
    calls = Path(os.environ["CALLS"])
    calls.write_text(calls.read_text() + "x")
    if str(len(calls.read_text())) in os.environ["KILL_AT"].split(","):
        os._exit(1)
    return {"m": 1.0}, {}, {}


@pytest.fixture
def killed(monkeypatch, tmp_path):
    def scorer(at):
        monkeypatch.setenv("CALLS", str(tmp_path / "calls"))
        monkeypatch.setenv("KILL_AT", at)
        (tmp_path / "calls").write_text("")
        made.append(run._Scorer(_killed_at))
        return made[-1]

    made = []
    yield scorer
    for one in made:
        one.close()


def test_a_dead_metric_process_costs_one_clip(bench, killed, tmp_path):
    _, rows = results.read(bench(tmp_path, scorer=killed("2")))
    assert [r["scores"].get("m") for r in rows] == [1.0, None, 1.0, 1.0, 1.0, 1.0, 1.0]
    assert next(iter(rows[1]["errors"].values())).startswith("score: BrokenProcessPool")


def test_a_metric_process_that_dies_twice_stops_the_run(bench, killed, tmp_path):
    with pytest.raises(SystemExit, match="died on two clips in a row, at p1_002"):
        bench(tmp_path, scorer=killed("2,3"))
    _, rows = results.read(tmp_path / "noisy" / "gtcrn.jsonl")
    assert [r["id"] for r in rows] == ["p1_000", "p1_001"]
    _, rows = results.read(bench(tmp_path, scorer=killed("")))
    assert [r["scores"].get("m") for r in rows] == [1.0, None, 1.0, 1.0, 1.0, 1.0, 1.0]
