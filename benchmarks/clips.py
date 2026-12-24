"""The clips of the board: pinned datasets, a seeded manifest and a local clip cache.

A manifest names the clips of one set in a fixed order. Every engine reads the same
clips, ``--limit`` takes a prefix of them, and ``--part i/n`` takes every n-th one.

The clips are a seeded sample of the whole split. The choice reads only the id columns of
the parquet files, and the audio comes from the row groups that hold the chosen clips
(about 1.3 GB for 100 VCTK clips).

``voicebank`` is the VoiceBank-DEMAND test set, with two speakers. ``vctk`` and
``vctk_pairs`` use VCTK (109 speakers), microphone ``mic1`` only: each utterance is
recorded twice. A VCTK set takes five clips of one speaker at most. The number is a
choice of this benchmark, so that no voice has more than 5 % of 100 clips.

Make a manifest once and commit it::

    python -m benchmarks.clips --set vctk --n 100 --seed 1234

Print the clip count, the speakers and the durations of a manifest::

    python -m benchmarks.clips --set vctk --stats
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

MANIFEST_DIR = Path(__file__).resolve().parent / "manifests"
CACHE_DIR = Path(__file__).resolve().parent / "cache"


@dataclass(frozen=True)
class ClipSet:
    dataset: str
    revision: str
    split: str
    columns: tuple[str, ...]  # audio columns
    pairs: bool = False  # one clip holds two speakers
    per_speaker: Optional[int] = None  # most clips of one speaker


_VCTK = dict(dataset="sanchit-gandhi/vctk", revision="73ef4ee7d49a6fed4ea1efd65f82b4c95faeb9de",
             split="train", columns=("audio",), per_speaker=5)

SETS = {
    # CC BY 4.0, as its Hugging Face card says
    "voicebank": ClipSet("JacobLinCool/VoiceBank-DEMAND-16k",
                         "4497db342d7312978c45690591fda86117831940", "test", ("clean", "noisy")),
    # CC BY 4.0, VCTK 0.92: https://datashare.ed.ac.uk/handle/10283/3443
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


def _files(clip_set: ClipSet) -> list[str]:
    """The names of the parquet files of the split."""
    from huggingface_hub import HfFileSystem

    pattern = f"datasets/{clip_set.dataset}@{clip_set.revision}/data/{clip_set.split}-*.parquet"
    return sorted(path.rsplit("/", 1)[1] for path in HfFileSystem().glob(pattern))


def _parquet(clip_set: ClipSet, name: str):
    """A parquet file on the Hub. Only the byte ranges that are read are downloaded."""
    import pyarrow.parquet as pq  # comes with the ``datasets`` of the benchmark extra
    from huggingface_hub import HfFileSystem

    path = f"datasets/{clip_set.dataset}@{clip_set.revision}/data/{name}"
    return pq.ParquetFile(HfFileSystem().open(path, cache_type="bytes", block_size=2**16))


def _id_columns(clip_set: ClipSet) -> list[str]:
    return ["speaker_id", "file"] if clip_set.columns == ("audio",) else ["id"]


def _row_id(row) -> str:
    # VCTK: ``speaker_id`` and ``text_id`` name two recordings, the file name names one
    return Path(row["file"]).stem if "file" in row else str(row["id"])


def _index(clip_set: ClipSet) -> list[dict]:
    """Id, speaker and place of each usable row of the split, with no audio read."""
    index = []
    for name in _files(clip_set):
        parquet = _parquet(clip_set, name)
        rows = iter(parquet.read(columns=_id_columns(clip_set)).to_pylist())
        for group in range(parquet.num_row_groups):
            for row_index in range(parquet.metadata.row_group(group).num_rows):
                row = next(rows)
                uid = _row_id(row)
                if "file" in row and not uid.endswith("_mic1"):
                    continue
                index.append({"id": uid, "speaker": str(row.get("speaker_id", uid.split("_")[0])),
                              "where": [name, group, row_index]})
    return index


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


def build_manifest(name: str, n: int, seed: int, cache_dir: Path = CACHE_DIR) -> dict:
    """Choose ``n`` clips of set ``name`` by ``seed``, fetch them and record their durations."""
    clip_set = SETS[name]
    index = _index(clip_set)
    clips: list[dict] = []
    used: Counter = Counter()
    held = None  # first half of a pair
    for i in np.random.default_rng(seed).permutation(len(index)):
        row = index[i]
        if clip_set.per_speaker and used[row["speaker"]] >= clip_set.per_speaker:
            continue
        if clip_set.pairs and held is None:
            held = row
            continue
        if held and held["speaker"] == row["speaker"]:
            continue
        halves = [held, row] if held else [row]
        held = None
        used.update(half["speaker"] for half in halves)
        clips.append({"id": "+".join(half["id"] for half in halves),
                      "where": [half["where"] for half in halves]})
        if len(clips) == n:
            break
    else:
        raise ValueError(f"{name}: the split gives {len(clips)} clips, not {n}")
    manifest = {"set": name, "dataset": clip_set.dataset, "revision": clip_set.revision,
                "split": clip_set.split, "seed": seed, "clips": clips}
    for clip, entry in zip(load_clips(manifest, list(range(n)), cache_dir), clips):
        # below one 16-bit step of RMS the residual holds no noise to scale
        if clip.noisy is not None and np.mean((clip.noisy - clip.clean) ** 2) < (1 / 32768) ** 2:
            raise ValueError(f"{clip.id}: the noisy-clean residual is silent")
        samples = len(clip.clean) if clip.second is None else min(len(clip.clean), len(clip.second))
        entry["seconds"] = round(samples / clip.sr, 3)
    return manifest


def stats(manifest: dict) -> str:
    seconds = [c["seconds"] for c in manifest["clips"]]
    speakers = {half.split("_")[0] for c in manifest["clips"] for half in c["id"].split("+")}
    return (f"{manifest['set']}: {len(seconds)} clips, {len(speakers)} speakers, "
            f"total {sum(seconds):.1f} s, mean {sum(seconds) / len(seconds):.2f} s, "
            f"min {min(seconds):.2f} s, max {max(seconds):.2f} s")


def load_manifest(name: str, folder: Path = MANIFEST_DIR) -> dict:
    return json.loads((folder / f"{name}.json").read_text())


def manifest_sha256(manifest: dict) -> str:
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def select(count: int, limit: Optional[int] = None, part: tuple[int, int] = (1, 1)) -> list[int]:
    """Manifest positions of part ``i`` of ``n`` within the first ``limit`` clips."""
    i, n = part
    if not 1 <= i <= n:
        raise ValueError(f"part {i}/{n}: i must be from 1 to n")
    return list(range(count if limit is None else min(limit, count)))[i - 1::n]


def _fetch(manifest: dict, clips: list[dict], folder: Path) -> None:
    """Read each row group that holds one of ``clips`` once, and write the clips."""
    clip_set = SETS[manifest["set"]]
    if manifest["revision"] != clip_set.revision:
        raise ValueError(f"the {manifest['set']} manifest names another revision; make it again")
    folder.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for clip in clips:
        for half, (name, group, row_index) in enumerate(clip["where"]):
            groups[name, group].append((clip, half, row_index))
    found: defaultdict = defaultdict(dict)
    columns = [*_id_columns(clip_set), *clip_set.columns]
    for (name, group), wanted in groups.items():
        rows = _parquet(clip_set, name).read_row_group(group, columns=columns).to_pylist()
        for clip, half, row_index in wanted:
            row = rows[row_index]
            found[clip["id"]][half] = (_row_id(row), *_decode(clip_set, row))
            if len(found[clip["id"]]) < len(clip["where"]):
                continue
            halves = [data for _, data in sorted(found.pop(clip["id"]).items())]
            read = "+".join(data[0] for data in halves)
            if read != clip["id"]:
                raise ValueError(f"the dataset gives {read!r} where the manifest names {clip['id']!r}")
            _, audio, sr = halves[0]
            if len(halves) == 2:
                audio = {**audio, "second": halves[1][1]["clean"]}
            # a name of its own: other processes can write the same clip, and a killed
            # run must not leave a cut file under the final name
            handle, partial = tempfile.mkstemp(dir=folder, suffix=".part.npz")
            with os.fdopen(handle, "wb") as out:
                np.savez(out, sr=sr, **audio)
            os.replace(partial, folder / f"{clip['id']}.npz")


def load_clips(manifest: dict, positions: list[int], cache_dir: Path = CACHE_DIR) -> Iterator[Clip]:
    """The clips at ``positions``. A clip that is not in the cache is downloaded once."""
    folder = Path(cache_dir) / f"{manifest['set']}-{manifest['revision'][:10]}"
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
    ap.add_argument("--cache", type=Path, default=CACHE_DIR)
    args = ap.parse_args(argv)
    if args.stats:
        print(stats(load_manifest(args.name, args.dir)))
        return 0
    manifest = build_manifest(args.name, args.n, args.seed, args.cache)
    args.dir.mkdir(parents=True, exist_ok=True)
    (args.dir / f"{args.name}.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(stats(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
