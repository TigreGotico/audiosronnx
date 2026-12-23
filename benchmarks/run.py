"""Score one engine under one condition: ``python -m benchmarks.run --engine E --condition C``.

The run writes one result file (:mod:`benchmarks.results`) and appends a row for each clip,
so a run that stops continues where it stopped. ``--engine input`` scores the untouched
input, the baseline of the paired differences. The metrics run in a second process, so the
times and the peak memory are those of the engine.

The committed manifests name the clips. A manifest that is made again can differ,
because numpy does not promise the same ``Generator`` stream in a later version.

A first load processes one second of noise: it fills the model cache, and a broken engine
stops the run there. ``load_s`` is the time of a second load, to the point where the model
sessions exist. It holds no download, and the operating system file cache is warm.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Callable, Optional

import numpy as np

import audiosronnx.resolver as _resolver
from audiosronnx import load_denoise, load_separate, load_sr
from audiosronnx.base import ENGINE_REGISTRY

from . import results
from .clips import CACHE_DIR, MANIFEST_DIR, load_clips, load_manifest, select
from .mix import CONDITIONS, degrade
from .score import keys, score

BENCH_DIR = Path(__file__).resolve().parent
OUT_DIR = BENCH_DIR / "results" / "published"

_DENOISE = ("noisy", "snr0", "snr5", "snr10", "snr20", "clean")
#: the conditions of each engine kind; ``input`` runs under all of them
_CONDITIONS = {"denoise": _DENOISE, "enhance": (*_DENOISE, "restore"),
               "sr": ("sr8k", "sr16k"), "separate": ("sep0db",)}
# The board compares fixed checkpoints. Without model=, dpdfnet follows the input rate.
_BOARD_KWARGS = {"dpdfnet": {"model": "dpdfnet2_48khz"}}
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
        files = [f for p in self.paths for f in (p, p + ".data") if os.path.isfile(f)]
        return sum(map(os.path.getsize, files)) if files else None


def _load(engine: str, condition: str, threads: Optional[int]) -> Callable:
    """``call(audio, rate) -> (outputs, rate)`` of an engine with its model sessions made."""
    if engine == "input":
        copies = 2 if condition == "sep0db" else 1
        return lambda audio, sr: ([audio] * copies, sr)
    kind = ENGINE_REGISTRY[engine].kind
    loader, method = _LOADERS[kind]
    model = loader(engine, num_threads=threads, **_BOARD_KWARGS.get(engine, {}))
    if hasattr(model, "_ensure_models"):  # deepfilternet makes its sessions in the constructor
        model._ensure_models()
    run_clip = getattr(model, method)

    def call(audio, sr):
        output, rate = run_clip(audio, sr)
        return (output if kind == "separate" else [output]), rate

    return call


def _versions() -> dict:
    from importlib.metadata import version

    import onnxruntime

    import audiosronnx

    return {"audiosronnx": audiosronnx.__version__, "speechonnxmetrics": version("speechonnxmetrics"),
            "onnxruntime": onnxruntime.__version__}


def _commit() -> str:
    return subprocess.check_output(["git", "-C", str(BENCH_DIR), "rev-parse", "HEAD"], text=True).strip()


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


def run(engine: str, condition: str, out_dir: Path = OUT_DIR, *, limit: Optional[int] = None,
        part: tuple[int, int] = (1, 1), threads: int = 4, manifest_dir: Path = MANIFEST_DIR,
        cache_dir: Path = CACHE_DIR, scorer: Callable = score, clock: Callable = time.perf_counter,
        peak_mb: Callable = _peak_mb) -> Path:
    """Score the clips of one part that the result file does not hold yet. Gives the file."""
    if engine != "input":
        kind = ENGINE_REGISTRY[engine].kind
        if condition not in _CONDITIONS[kind]:
            raise SystemExit(f"{engine} is a {kind} engine; its conditions are {', '.join(_CONDITIONS[kind])}")
    set_name = CONDITIONS[condition]
    manifest = load_manifest(set_name, manifest_dir)
    positions = select(len(manifest["clips"]), limit, part)
    name = engine if part == (1, 1) else f"{engine}.part{part[0]}of{part[1]}"
    path = Path(out_dir) / condition / f"{name}.jsonl"

    rate = {"sr8k": 8000, "sr16k": 16000}.get(condition, 16000 if set_name == "voicebank" else 48000)
    noise = (0.1 * np.random.default_rng(0).standard_normal(rate)).astype(np.float32)
    with _SizeProbe() as probe:
        _load(engine, condition, threads)(noise, rate)  # fills the model cache; a broken engine stops here
    start = clock()
    call = _load(engine, condition, threads)
    load_s = clock() - start
    call(noise, rate)  # so that the first clip does not pay for the warm-up

    header = {"engine": engine, "condition": condition, "set": set_name, "dataset": manifest["dataset"],
              "revision": manifest["revision"], "seed": manifest["seed"], "threads": threads,
              "manifest_sha256": hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
              "license": ENGINE_REGISTRY[engine].license if engine != "input" else None,
              "model_bytes": probe.total_bytes(), "versions": _versions(), "commit": _commit()}
    done = results.resume(path, header)
    todo = [p for p in positions if manifest["clips"][p]["id"] not in done]
    cpu = _cpu_name()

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
        else:
            scores, errors = scorer(condition, outputs, out_sr, refs, clip.sr, audio, sr)
        results.append(path, {"n": clip.position, "id": clip.id, "cpu": cpu,
                              "audio_s": round(len(audio) / sr, 3), "proc_s": proc_s,
                              "load_s": round(load_s, 3), "peak_mb": round(peak_mb(), 1),
                              "scores": scores, "errors": errors})
        print(f"{engine} {condition}: {clip.position + 1} {clip.id}", file=sys.stderr)
    return path


def _part(text: str) -> tuple[int, int]:
    i, n = text.split("/")
    return int(i), int(n)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True, choices=["input", *sorted(ENGINE_REGISTRY)])
    ap.add_argument("--condition", required=True, choices=list(CONDITIONS))
    ap.add_argument("--limit", type=int, help="score a prefix of the manifest")
    ap.add_argument("--part", type=_part, default=(1, 1), help="i/n: every n-th clip from the i-th")
    ap.add_argument("--threads", type=int, default=4, help="engine threads and CPU cores")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--manifests", type=Path, default=MANIFEST_DIR)
    ap.add_argument("--cache", type=Path, default=CACHE_DIR)
    args = ap.parse_args(argv)

    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        pool.submit(int).result()  # start the metrics process before this one is pinned
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[: args.threads])
        path = run(args.engine, args.condition, args.out, limit=args.limit, part=args.part,
                   threads=args.threads, manifest_dir=args.manifests, cache_dir=args.cache,
                   scorer=lambda *a: pool.submit(score, *a).result())
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
