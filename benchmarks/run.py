"""Score one engine under one condition: ``python -m benchmarks.run --engine E --condition C``.

The run writes one result file (:mod:`benchmarks.results`) and appends a row for each clip,
so a run that stops continues where it stopped. ``--engine input`` scores the untouched
input, the baseline of the paired differences. The metrics run in a second process, so the
times and the peak memory are those of the engine.

A manifest names the clips. A manifest that is made again can differ, because numpy does
not promise the same ``Generator`` stream in a later version.

``--engine`` takes several names, ``--kind`` all engines of a kind with ``input``, and
``--condition`` several conditions. Each engine and condition then runs in its own process.

A process of its own fills the clip cache and the model cache first, and processes one
second of noise. An engine that cannot load leaves ``<engine>.error`` with the reason
instead of a result file. ``load_s`` is the time to build the
engine and to make its model sessions in the engine process. It holds no download and no
inference, and the operating system file cache is warm.
"""
from __future__ import annotations

import os
import sys

from .pin import DEFAULT_THREADS, pin

_ALL_CPUS = os.sched_getaffinity(0)
if __name__ == "__main__":
    pin(sys.argv[1:])  # before NumPy is imported

import argparse
import hashlib
import platform
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from multiprocessing import get_context
from pathlib import Path
from typing import Callable, Optional

import numpy as np

import audiosronnx._kaiser as _kaiser
import audiosronnx.resolver as _resolver
from audiosronnx import load_denoise, load_separate, load_sr
from audiosronnx.base import ENGINE_REGISTRY

from . import results
from .clips import CACHE_DIR, MANIFEST_DIR, load_clips, load_manifest, manifest_sha256, select
from .mix import CONDITIONS, degrade
from .score import NO_FACTS, keys, score

BENCH_DIR = Path(__file__).resolve().parent
OUT_DIR = BENCH_DIR / "results" / "published"

_DENOISE = ("noisy", "snr0", "snr5", "snr10", "snr20", "clean")
#: the conditions of each engine kind; ``input`` runs under all of them
_CONDITIONS = {"denoise": _DENOISE, "enhance": (*_DENOISE, "restore"),
               "sr": ("sr8k", "sr16k"), "separate": ("sep0db",)}
# A row of an engine name scores the engine as load_*() gives it. A fixed checkpoint has a
# row with its own name.
VARIANTS = {"dpdfnet-48k": ("dpdfnet", {"model": "dpdfnet2_48khz"})}
_LOADERS = {"sr": (load_sr, "upscale"), "denoise": (load_denoise, "denoise"),
            "enhance": (load_denoise, "denoise"), "separate": (load_separate, "separate")}


class _SizeProbe:
    """Record every ONNX file that an engine resolves, to give the size of its models."""

    def __init__(self):
        self.paths: set[str] = set()

    def __enter__(self):
        import audiosronnx.engines as engines

        original = _resolver.resolve

        def wrapped(*args, **kwargs):
            path = original(*args, **kwargs)
            self.paths.add(path)
            return path

        # engines import resolve by name, so their module bindings change too
        self._original = original
        self._patched = [m for m in (_resolver, *vars(engines).values())
                         if getattr(m, "resolve", None) is original]
        for module in self._patched:
            module.resolve = wrapped
        return self

    def __exit__(self, *exc):
        for module in self._patched:
            module.resolve = self._original

    def total_bytes(self) -> Optional[int]:
        files = {os.path.realpath(f) for p in self.paths for f in (p, p + ".data") if os.path.isfile(f)}
        return sum(map(os.path.getsize, files)) if files else None


@contextmanager
def _session_seconds(clock: Callable):
    """The time of each ``onnxruntime.InferenceSession`` that is made inside the block."""
    import onnxruntime

    make, spent = onnxruntime.InferenceSession, []

    def timed(*args, **kwargs):
        start = clock()
        session = make(*args, **kwargs)
        spent.append(clock() - start)
        return session

    onnxruntime.InferenceSession = timed
    try:
        yield spent
    finally:
        onnxruntime.InferenceSession = make


def _load(engine: str, condition: str, threads: Optional[int]) -> Callable:
    """``call(audio, rate) -> (outputs, rate)`` of a row name."""
    if engine == "input":
        copies = 2 if condition == "sep0db" else 1
        return lambda audio, sr: ([audio] * copies, sr)
    alias, kwargs = VARIANTS.get(engine, (engine, {}))
    kind = ENGINE_REGISTRY[alias].kind
    loader, method = _LOADERS[kind]
    run_clip = getattr(loader(alias, num_threads=threads, **kwargs), method)

    def call(audio, sr):
        output, rate = run_clip(audio, sr)
        return (output if kind == "separate" else [output]), rate

    return call


def _versions() -> dict:
    from importlib.metadata import version

    import onnxruntime

    import audiosronnx

    return {"audiosronnx": audiosronnx.__version__, "speechonnxmetrics": version("speechonnxmetrics"),
            "onnxruntime": onnxruntime.__version__, "numpy": np.__version__,
            "speakeronnx": version("speakeronnx")}


def _code_sha256() -> str:
    """One hash of the code that makes the clips and scores them."""
    digest = hashlib.sha256()
    for path in (BENCH_DIR / "mix.py", BENCH_DIR / "score.py", Path(_kaiser.__file__)):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def engines_for(condition: str, kinds: Optional[list[str]] = None, skip_nc: bool = False) -> list[str]:
    """The row names that run under ``condition``, of ``kinds`` when given."""
    found = []
    for name in sorted([*ENGINE_REGISTRY, *VARIANTS]):
        entry = ENGINE_REGISTRY[VARIANTS.get(name, (name,))[0]]
        if condition not in _CONDITIONS[entry.kind] or (kinds and entry.kind not in kinds):
            continue
        if not (skip_nc and "NC" in entry.license.upper()):
            found.append(name)
    return found


def _commit() -> str:
    """The commit, with ``-dirty`` when the code differs from it."""
    git = ["git", "-C", str(BENCH_DIR.parent)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    # results, manifests and docs are what a run writes
    changed = subprocess.check_output(
        [*git, "status", "--porcelain", "--", ".", ":(exclude)benchmarks/results",
         ":(exclude)benchmarks/manifests", ":(exclude)docs"], text=True)
    return head + ("-dirty" if changed else "")


def _cpu_name() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as info:
            for line in info:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux gives KiB


def _noise_rate(condition: str) -> int:
    return {"sr8k": 8000, "sr16k": 16000}.get(condition, 16000 if CONDITIONS[condition] == "voicebank" else 48000)


def _first_load(engine: str, condition: str, threads: int, manifest: dict, positions: list[int],
                cache_dir: Path) -> Optional[str]:
    """Fill the clip cache and the model cache. Give the error of an engine that cannot load
    or process noise. ``main`` runs it in a process of its own, so that none of it is in the
    peak memory of the engine."""
    for _ in load_clips(manifest, positions, cache_dir):
        pass
    rate = _noise_rate(condition)
    noise = (0.1 * np.random.default_rng(0).standard_normal(rate)).astype(np.float32)
    try:
        _load(engine, condition, threads)(noise, rate)
    except Exception as exc:  # noqa: BLE001 - written to the error file
        return f"{type(exc).__name__}: {exc}"[:200]
    return None


class _Scorer:
    """``function`` in a process of its own, with a new process after one that died."""

    def __init__(self, function: Callable):
        self._function = function
        self._pool = self._new_pool()

    @staticmethod
    def _new_pool() -> ProcessPoolExecutor:
        # the metrics are not part of the speed measurement, so their process has every core
        return ProcessPoolExecutor(1, mp_context=get_context("spawn"), initializer=os.sched_setaffinity,
                                   initargs=(0, _ALL_CPUS))

    def __call__(self, *args):
        try:
            return self._pool.submit(self._function, *args).result()
        except BrokenProcessPool:
            self._pool.shutdown()
            self._pool = self._new_pool()
            raise

    def close(self) -> None:
        self._pool.shutdown()


def run(engine: str, condition: str, out_dir: Path = OUT_DIR, *, limit: Optional[int] = None,
        part: tuple[int, int] = (1, 1), threads: int = DEFAULT_THREADS, retry_failed: bool = False,
        manifest_dir: Path = MANIFEST_DIR, cache_dir: Path = CACHE_DIR, scorer: Callable = score,
        first_load: Callable = _first_load, clock: Callable = time.perf_counter,
        peak_mb: Callable = _peak_mb) -> Path:
    """Score the clips of one part that the result file does not hold yet. Gives the file."""
    entry = None if engine == "input" else ENGINE_REGISTRY[VARIANTS.get(engine, (engine, {}))[0]]
    if entry and condition not in _CONDITIONS[entry.kind]:
        raise SystemExit(f"{engine} is a {entry.kind} engine; its conditions are {', '.join(_CONDITIONS[entry.kind])}")
    set_name = CONDITIONS[condition]
    manifest = load_manifest(set_name, manifest_dir)
    positions = select(len(manifest["clips"]), limit, part)
    name = engine if part == (1, 1) else f"{engine}.part{part[0]}of{part[1]}"
    path = Path(out_dir) / condition / f"{name}.jsonl"

    broken = Path(out_dir) / condition / f"{engine}.error"
    failure = first_load(engine, condition, threads, manifest, sorted({0, *positions}), cache_dir)
    if failure:
        broken.parent.mkdir(parents=True, exist_ok=True)
        broken.write_text(" ".join(failure.split()) + "\n", encoding="utf-8")
        raise SystemExit(f"{engine} does not load: {failure}")
    broken.unlink(missing_ok=True)
    # the first clip of the manifest makes the sessions, as an engine can choose its graph by the clip
    audio, sr, _ = degrade(condition, next(load_clips(manifest, [0], cache_dir)), manifest["seed"])
    with _SizeProbe() as probe:
        start = clock()
        call = _load(engine, condition, threads)
        built = clock() - start
        with _session_seconds(clock) as sessions:
            try:
                call(audio, sr)
            except Exception:  # noqa: BLE001 - the clip gets its row below
                rate = _noise_rate(condition)
                call((0.1 * np.random.default_rng(0).standard_normal(rate)).astype(np.float32), rate)
    load_s = built + sum(sessions)

    header = {"engine": engine, "condition": condition, "set": set_name, "dataset": manifest["dataset"],
              "revision": manifest["revision"], "seed": manifest["seed"], "threads": threads,
              "clips": len(manifest["clips"]), "manifest_sha256": manifest_sha256(manifest),
              "license": entry.license if entry else None,
              "model_bytes": probe.total_bytes(), "versions": _versions(), "commit": _commit(),
              "code_sha256": _code_sha256()}
    done = results.resume(path, header, retry_failed)
    todo = [p for p in positions if manifest["clips"][p]["id"] not in done]
    cpu = _cpu_name()

    died = False  # the metric process died on the clip before this one
    for clip in load_clips(manifest, todo, cache_dir):
        audio, sr, refs = degrade(condition, clip, manifest["seed"])
        try:
            start = clock()
            outputs, out_sr = call(audio, sr)
            proc_s = round(clock() - start, 6)
        except Exception as exc:  # noqa: BLE001 - a failed clip stays in the file
            proc_s = None
            scores = dict.fromkeys(keys(condition))
            errors = dict.fromkeys(scores, f"engine: {type(exc).__name__}: {exc}"[:200])
            facts = NO_FACTS
        else:
            try:
                scores, errors, facts = scorer(condition, outputs, out_sr, refs, clip.sr, audio, sr)
                died = False
            except Exception as exc:  # noqa: BLE001 - the row keeps the reason, the run goes on
                if died and isinstance(exc, BrokenProcessPool):
                    raise SystemExit(f"the metric process died on two clips in a row, at {clip.id}. "
                                     "Run the command again to continue.")
                died = isinstance(exc, BrokenProcessPool)
                scores = dict.fromkeys(keys(condition))
                errors = dict.fromkeys(scores, f"score: {type(exc).__name__}: {exc}"[:200])
                facts = NO_FACTS
        results.append(path, {"n": clip.position, "id": clip.id, "cpu": cpu,
                              "audio_s": round(len(audio) / sr, 3), "proc_s": proc_s,
                              "load_s": round(load_s, 3), "peak_mb": round(peak_mb(), 1),
                              **facts, "scores": scores, "errors": errors})
        print(f"{engine} {condition}: {clip.position + 1} {clip.id}", file=sys.stderr)
    header, rows = results.read(path)
    results.write(path, header, sorted(rows, key=lambda row: row["n"]))  # a retry appends old clips
    return path


def _apart(function: Callable, *args):
    """Call ``function`` in a new process that ends with the call."""
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        return pool.submit(function, *args).result()


def _part(text: str) -> tuple[int, int]:
    i, n = text.split("/")
    return int(i), int(n)


def _board(jobs: list[tuple[str, str]], args: argparse.Namespace) -> int:
    """Each job in its own process, so that the peak memory of a row is that of its engine."""
    if not jobs:
        raise SystemExit("no engine of these kinds runs under these conditions")
    shared = ["--threads", str(args.threads), "--out", str(args.out), "--manifests", str(args.manifests),
              "--cache", str(args.cache), "--part", "{}/{}".format(*args.part)]
    if args.limit is not None:
        shared += ["--limit", str(args.limit)]
    if args.retry_failed:
        shared.append("--retry-failed")
    failed = []
    for engine, condition in jobs:
        command = [sys.executable, "-m", "benchmarks.run", "--engine", engine, "--condition", condition, *shared]
        # this process is pinned, and each job pins itself again from every CPU
        if subprocess.run(command, preexec_fn=lambda: os.sched_setaffinity(0, _ALL_CPUS)).returncode:
            failed.append(f"{engine} {condition}")
    if failed:
        print(f"failed: {', '.join(failed)}", file=sys.stderr)
    return 1 if failed else 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--engine", nargs="+", choices=["input", *sorted([*ENGINE_REGISTRY, *VARIANTS])])
    which.add_argument("--kind", nargs="+", choices=sorted(_CONDITIONS), help="every engine of the kinds, and input")
    ap.add_argument("--skip-nc", action="store_true", help="leave out engines with non-commercial weights")
    ap.add_argument("--condition", required=True, nargs="+", choices=list(CONDITIONS))
    ap.add_argument("--limit", type=int, help="score a prefix of the manifest")
    ap.add_argument("--part", type=_part, default=(1, 1), help="i/n: every n-th clip from the i-th")
    ap.add_argument("--threads", type=int, default=DEFAULT_THREADS, help="engine threads and CPU cores")
    ap.add_argument("--retry-failed", action="store_true", help="score the clips with an error again")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--manifests", type=Path, default=MANIFEST_DIR)
    ap.add_argument("--cache", type=Path, default=CACHE_DIR)
    args = ap.parse_args(argv)

    jobs = []
    for condition in args.condition:
        if args.kind:
            names = engines_for(condition, args.kind, args.skip_nc)
            names = ["input", *names] if names else []
        else:
            allowed = {"input", *engines_for(condition, skip_nc=args.skip_nc)}
            names = [e for e in args.engine if not args.skip_nc or e in allowed]
        jobs += [(engine, condition) for engine in names]
    if len(jobs) != 1:
        return _board(jobs, args)
    (engine, condition), = jobs

    scorer = _Scorer(score)
    try:
        path = run(engine, condition, args.out, limit=args.limit, part=args.part,
                   threads=args.threads, retry_failed=args.retry_failed, manifest_dir=args.manifests,
                   cache_dir=args.cache, first_load=lambda *a: _apart(_first_load, *a), scorer=scorer)
    finally:
        scorer.close()
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
