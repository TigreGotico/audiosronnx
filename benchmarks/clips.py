"""The clips of the board: pinned datasets, a seeded manifest and a local clip cache.

A manifest names the clips of one set in a fixed order. Every engine reads the same
clips, ``--limit`` takes a prefix of them, and ``--part i/n`` takes every n-th one.

Make a manifest once (this streams the dataset) and commit it::

    python -m benchmarks.clips --set vctk --n 100 --seed 1234

Print the clip count, the speakers and the durations of a manifest::

    python -m benchmarks.clips --set vctk --stats
"""
from __future__ import annotations

import argparse
import io
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

MANIFEST_DIR = Path(__file__).resolve().parent / "manifests"

#: rows that the seeded stream shuffle holds; it covers the whole VoiceBank test set
SHUFFLE_BUFFER = 1000


@dataclass(frozen=True)
class ClipSet:
    dataset: str
    revision: str
    split: str
    columns: tuple[str, ...]  # audio columns
    pairs: bool = False  # one clip holds two speakers
    per_speaker: Optional[int] = None  # most clips of one speaker


# VCTK is stored speaker after speaker, so a cap makes 100 clips span 20 speakers or more.
_VCTK = dict(dataset="sanchit-gandhi/vctk", revision="73ef4ee7d49a6fed4ea1efd65f82b4c95faeb9de",
             split="train", columns=("audio",), per_speaker=5)

SETS = {
    "voicebank": ClipSet("JacobLinCool/VoiceBank-DEMAND-16k",
                         "4497db342d7312978c45690591fda86117831940", "test", ("clean", "noisy")),
    "vctk": ClipSet(**_VCTK),
    "vctk_pairs": ClipSet(**_VCTK, pairs=True),
}


@dataclass
class Clip:
    position: int  # place in the manifest
    id: str
    sr: int
    clean: np.ndarray  # mono float32, as are the two below
    noisy: Optional[np.ndarray] = None  # voicebank
    second: Optional[np.ndarray] = None  # vctk_pairs: the other speaker


def _extract_audio(cell) -> tuple[np.ndarray, int]:
    """``(mono float32, sample_rate)`` of an undecoded HF audio cell ``{"bytes", "path"}``.

    soundfile decodes the bytes, so ``datasets`` never decodes audio: its 4.x
    decoder needs ``torchcodec``, and that needs torch.
    """
    import soundfile as sf

    audio, sr = sf.read(io.BytesIO(cell["bytes"]), dtype="float32", always_2d=True)
    return audio.mean(axis=1), int(sr)


def _stream(clip_set: ClipSet, seed: Optional[int] = None, buffer_size: int = SHUFFLE_BUFFER):
    """The split as a stream with undecoded audio, shuffled when ``seed`` is given."""
    from datasets import Audio, load_dataset

    ds = load_dataset(clip_set.dataset, split=clip_set.split, streaming=True, revision=clip_set.revision)
    for column in clip_set.columns:
        ds = ds.cast_column(column, Audio(decode=False))
    return ds if seed is None else ds.shuffle(seed=seed, buffer_size=buffer_size)


def _row_id(row) -> str:
    return str(row["id"]) if "id" in row else f"{row['speaker_id']}_{row['text_id']}"


def _decode(clip_set: ClipSet, row) -> tuple[dict[str, np.ndarray], int]:
    if clip_set.columns == ("audio",):
        clean, sr = _extract_audio(row["audio"])
        return {"clean": clean}, sr
    clean, sr = _extract_audio(row["clean"])
    noisy, noisy_sr = _extract_audio(row["noisy"])
    if noisy_sr != sr:
        raise ValueError(f"{_row_id(row)}: clean is at {sr} Hz and noisy at {noisy_sr} Hz")
    n = min(len(clean), len(noisy))
    return {"clean": clean[:n], "noisy": noisy[:n]}, sr


def build_manifest(name: str, n: int, seed: int) -> dict:
    """Name the first ``n`` clips of the seeded stream of set ``name``."""
    clip_set = SETS[name]
    clips: list[dict] = []
    seen: set[str] = set()
    used: Counter = Counter()
    held = None  # first half of a pair
    for row_index, row in enumerate(_stream(clip_set, seed)):
        uid = _row_id(row)
        speaker = str(row.get("speaker_id", ""))
        if uid in seen or (clip_set.per_speaker and used[speaker] >= clip_set.per_speaker):
            continue
        seen.add(uid)
        if held and held[1] == speaker:
            continue
        audio, sr = _decode(clip_set, row)
        # one 16-bit step: below it the residual holds no noise to scale
        if "noisy" in audio and np.abs(audio["noisy"] - audio["clean"]).max() < 1 / 32768:
            raise ValueError(f"{uid}: the noisy-clean residual is silent")
        this = (uid, speaker, row_index, len(audio["clean"]) / sr)
        if clip_set.pairs and held is None:
            held = this
            continue
        halves = [held, this] if held else [this]
        held = None
        used.update(half[1] for half in halves)
        clips.append({"id": "+".join(half[0] for half in halves),
                      "rows": [half[2] for half in halves],
                      "seconds": round(min(half[3] for half in halves), 3)})
        if len(clips) == n:
            return {"set": name, "dataset": clip_set.dataset, "revision": clip_set.revision,
                    "split": clip_set.split, "seed": seed, "shuffle_buffer": SHUFFLE_BUFFER,
                    "clips": clips}
    raise ValueError(f"{name}: the stream gives {len(clips)} clips, not {n}")


def stats(manifest: dict) -> str:
    seconds = [c["seconds"] for c in manifest["clips"]]
    speakers = {half.split("_")[0] for c in manifest["clips"] for half in c["id"].split("+")}
    return (f"{manifest['set']}: {len(seconds)} clips, {len(speakers)} speakers, "
            f"total {sum(seconds):.1f} s, mean {sum(seconds) / len(seconds):.2f} s, "
            f"min {min(seconds):.2f} s, max {max(seconds):.2f} s")


def load_manifest(name: str, folder: Path = MANIFEST_DIR) -> dict:
    return json.loads((folder / f"{name}.json").read_text())


def select(count: int, limit: Optional[int] = None, part: tuple[int, int] = (1, 1)) -> list[int]:
    """Manifest positions of part ``i`` of ``n`` within the first ``limit`` clips."""
    i, n = part
    if not 1 <= i <= n:
        raise ValueError(f"part {i}/{n}: i must be from 1 to n")
    return list(range(count if limit is None else min(limit, count)))[i - 1::n]


def _fetch(manifest: dict, clips: list[dict], folder: Path) -> None:
    """Stream the set once and write each of ``clips`` to the cache."""
    clip_set = SETS[manifest["set"]]
    if manifest["revision"] != clip_set.revision:
        raise ValueError(f"the {manifest['set']} manifest names another revision; make it again")
    folder.mkdir(parents=True, exist_ok=True)
    waiting = {row: clip for clip in clips for row in clip["rows"]}
    found: dict[int, tuple[str, dict, int]] = {}
    for row_index, row in enumerate(_stream(clip_set, manifest["seed"], manifest["shuffle_buffer"])):
        if row_index not in waiting:
            continue
        clip = waiting.pop(row_index)
        found[row_index] = (_row_id(row), *_decode(clip_set, row))
        if all(r in found for r in clip["rows"]):
            halves = [found.pop(r) for r in clip["rows"]]
            streamed = "+".join(half[0] for half in halves)
            if streamed != clip["id"]:
                raise ValueError(f"the stream gives {streamed!r} where the manifest names {clip['id']!r}")
            _, audio, sr = halves[0]
            if len(halves) == 2:
                audio = {**audio, "second": halves[1][1]["clean"]}
            # a killed run must not leave a cut file under the final name
            partial = folder / f"{clip['id']}.part.npz"
            np.savez(partial, sr=sr, **audio)
            partial.replace(folder / f"{clip['id']}.npz")
        if not waiting:
            return
    raise ValueError(f"the stream ended before {len(waiting)} rows of the manifest")


def load_clips(manifest: dict, positions: list[int], cache_dir: Path) -> Iterator[Clip]:
    """The clips at ``positions``. A clip that is not in the cache is streamed once."""
    folder = Path(cache_dir) / f"{manifest['set']}-{manifest['revision'][:10]}-s{manifest['seed']}"
    wanted = [manifest["clips"][p] for p in positions]
    missing = [c for c in wanted if not (folder / f"{c['id']}.npz").is_file()]
    if missing:
        _fetch(manifest, missing, folder)
    for position, clip in zip(positions, wanted):
        with np.load(folder / f"{clip['id']}.npz") as data:
            audio = {key: data[key] for key in data.files if key != "sr"}
            yield Clip(position, clip["id"], int(data["sr"]), **audio)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, choices=list(SETS), dest="name")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--stats", action="store_true", help="describe the manifest on disk; no download")
    ap.add_argument("--dir", type=Path, default=MANIFEST_DIR)
    args = ap.parse_args(argv)
    if args.stats:
        print(stats(load_manifest(args.name, args.dir)))
        return 0
    manifest = build_manifest(args.name, args.n, args.seed)
    args.dir.mkdir(parents=True, exist_ok=True)
    (args.dir / f"{args.name}.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(stats(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
