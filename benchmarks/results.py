"""Result files: one JSON line of header, then one line for each clip.

A row holds the clip (``n`` is its place in the manifest), the CPU, the times, the peak
memory of the engine process up to that clip, the delay, correlation and length difference of
the output against the reference, and ``scores`` with ``errors``.

Join the parts of a split run; ``--limit`` is the one of the run::

    python -m benchmarks.results merge OUT PART... [--limit N]

Compare two engines under one condition, clip by clip::

    python -m benchmarks.results compare A.jsonl B.jsonl
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np

from .clips import MANIFEST_DIR, load_manifest, manifest_sha256, select


def _line(record: dict) -> str:
    return json.dumps(record, sort_keys=True) + "\n"


def read(path: Path) -> tuple[Optional[dict], list[dict]]:
    """``(header, rows)`` of the complete lines. A line with no newline was cut by a kill."""
    complete = path.read_text(encoding="utf-8").split("\n")[:-1]
    if not complete:
        return None, []
    header, *rows = [json.loads(line) for line in complete]
    return header["header"], rows


def resume(path: Path, header: dict, retry_failed: bool = False) -> set[str]:
    """Make ``path`` ready for appends and give the ids of the clips that it holds.

    A cut last line is removed, and with ``retry_failed`` so is each row with an error. A
    file of another run is refused, and so is a file that a changed tree made: two changed
    trees have one commit name.
    """
    found, rows = read(path) if path.is_file() else (None, [])
    if found is not None and found != header:
        differ = sorted(k for k in {*found, *header} if found.get(k) != header.get(k))
        raise SystemExit(f"{path} is from another run: {', '.join(differ)} differ. "
                         "Remove it or give another --out.")
    if found is not None and found["commit"].endswith("-dirty"):
        raise SystemExit(f"{path} is from a changed tree. Commit the change, then remove the file.")
    if retry_failed:
        rows = [row for row in rows if not row["errors"]]
    write(path, header, rows)
    return {row["id"] for row in rows}


def write(path: Path, header: dict, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text("".join(map(_line, [{"header": header}, *rows])), encoding="utf-8")
    partial.replace(path)


def append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as out:
        out.write(_line(row))


def merge(out: Path, parts: list[Path], manifest_dir: Path = MANIFEST_DIR, limit: Optional[int] = None) -> None:
    """Join parts of one run into the file that a single run writes."""
    headers, rows = [], {}
    for part in parts:
        header, part_rows = read(part)
        headers.append(header)
        for row in part_rows:
            if row["id"] in rows:
                raise SystemExit(f"{part} repeats clip {row['id']}")
            rows[row["id"]] = row
    if any(header is None or header != headers[0] for header in headers):
        raise SystemExit("the parts are not from one run: their headers differ")
    manifest = load_manifest(headers[0]["set"], manifest_dir)
    if manifest_sha256(manifest) != headers[0]["manifest_sha256"]:
        raise SystemExit("the parts are from another manifest")
    wanted = [manifest["clips"][p]["id"] for p in select(len(manifest["clips"]), limit)]
    missing = [clip for clip in wanted if clip not in rows]
    if missing:
        raise SystemExit(f"the parts lack {len(missing)} clips: {', '.join(missing)}")
    write(out, headers[0], sorted(rows.values(), key=lambda row: row["n"]))


#: below this count an interval is not given: at 10 pairs a 95 % interval holds the true
#: mean in about 92 % of trials
MIN_PAIRS = 20


def bootstrap(values: list[float], seed: int = 0, resamples: int = 10000) -> tuple[float, float, float]:
    """``(mean, low, high)``: the mean and its 95 % percentile bootstrap interval."""
    x = np.asarray(values, dtype=np.float64)
    picks = np.random.default_rng(seed).integers(0, len(x), (resamples, len(x)))
    low, high = np.percentile(x[picks].mean(axis=1), [2.5, 97.5])
    return float(x.mean()), float(low), float(high)


def summarize(result: tuple[dict, list[dict]], baseline: tuple[dict, list[dict]]) -> dict:
    """For each score key, the mean over clips and the paired difference to ``baseline``.

    ``baseline`` is the result of engine ``input`` under the same condition, or of another
    engine to compare with. A pair is left out when one of its sides has no score;
    ``unpaired`` counts those clips. An interval needs ``MIN_PAIRS`` values.
    """
    (header, rows), (base_header, base_rows) = result, baseline
    for key in ("condition", "manifest_sha256"):
        if header[key] != base_header[key]:
            raise ValueError(f"the baseline has another {key}")
    if header["versions"]["speechonnxmetrics"] != base_header["versions"]["speechonnxmetrics"]:
        raise ValueError("the baseline has another speechonnxmetrics version")
    base = {row["id"]: row["scores"] for row in base_rows}
    summary = {}
    for key in sorted({k for row in rows for k in row["scores"]}):
        scored = {row["id"]: row["scores"][key] for row in rows if row["scores"].get(key) is not None}
        diffs = [value - base[i][key] for i, value in scored.items() if base.get(i, {}).get(key) is not None]
        entry = {"n": len(scored), "pairs": len(diffs), "unpaired": len(rows) - len(diffs),
                 "failed": dict(Counter(row["errors"][key] for row in rows if key in row["errors"]))}
        for name, values in (("", scored.values()), ("diff", diffs)):
            if not values:
                continue
            mean, low, high = bootstrap(list(values))
            entry[name or "mean"] = mean
            if len(values) >= MIN_PAIRS:
                entry[f"{name}_low" if name else "low"], entry[f"{name}_high" if name else "high"] = low, high
        summary[key] = entry
    return summary


def left_out(header: dict, rows: list[dict], other: dict) -> str:
    """Why a run cannot stand beside the run of header ``other``; empty when it can."""
    if header["commit"].endswith("-dirty"):
        return "made from a changed tree"
    if len({row["id"] for row in rows}) != header["clips"]:
        return f"{len(rows)} of {header['clips']} clips"
    if header["manifest_sha256"] != other["manifest_sha256"]:
        return "another manifest"
    if header["versions"]["speechonnxmetrics"] != other["versions"]["speechonnxmetrics"]:
        return "another speechonnxmetrics version"
    if header["threads"] != other["threads"]:
        return "another thread count"
    if header["code_sha256"] != other["code_sha256"]:
        return "other scoring code"
    if header["versions"]["numpy"] != other["versions"]["numpy"]:
        return "another NumPy version"
    return ""


#: score keys where a lower value is the better one
LOWER_IS_BETTER = {"lsd", "mel_l1", "mcd", "log_f0_rmse"}


def compare(a: Path, b: Path) -> str:
    """A table of engine ``a`` against engine ``b``, on the clips that both scored."""
    first, second = read(a), read(b)
    for path, (header, rows), other in ((a, first, second[0]), (b, second, first[0])):
        reason = left_out(header, rows, other)
        if reason:
            raise SystemExit(f"{path} cannot be compared: {reason}")
    names = first[0]["engine"], second[0]["engine"]
    scores = [{row["id"]: row["scores"] for row in rows} for _, rows in (first, second)]
    lines = [f"| metric | {names[0]} | {names[1]} | {names[0]} - {names[1]} [95 %] | pairs | |",
             "| --- | --- | --- | --- | --- | --- |"]
    for key, entry in summarize(first, second).items():
        ids = [i for i in scores[0] if all(of.get(i, {}).get(key) is not None for of in scores)]
        means = [f"{statistics.fmean(of[i][key] for i in ids):.3f}" if ids else "-" for of in scores]
        diff = f"{entry['diff']:+.3f}" if "diff" in entry else "-"
        note = f"no interval below {MIN_PAIRS} pairs"
        if "diff_low" in entry:
            diff += f" [{entry['diff_low']:+.3f}, {entry['diff_high']:+.3f}]"
            note = "no difference shown" if entry["diff_low"] <= 0 <= entry["diff_high"] else ""
        label = f"{key} ↓" if key in LOWER_IS_BETTER else key
        lines.append(f"| {label} | {means[0]} | {means[1]} | {diff} | {entry['pairs']} | {note} |")
    return "\n".join(lines)


def speed(rows: list[dict]) -> dict:
    """Speed and memory from the rows of one CPU, the one with the most rows."""
    cpu = Counter(row["cpu"] for row in rows).most_common(1)[0][0]
    mine = [row for row in rows if row["cpu"] == cpu]
    times = [row["proc_s"] / row["audio_s"] for row in mine if row["proc_s"] is not None]
    return {"cpu": cpu, "clips": len(times),
            "rtf": statistics.median(times) if times else None,
            "load_s": statistics.median(row["load_s"] for row in mine),
            "peak_mb": max(row["peak_mb"] for row in mine)}


def published_floor(published: Path, condition: str, engine: str, key: str) -> Optional[tuple[dict, dict]]:
    """``(header, {clip id: score})`` of a published result. ``None`` while nothing is
    published; after that, a result that is not there is an error."""
    if not any(published.glob("*/*.jsonl")):
        return None
    path = published / condition / f"{engine}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"no published result: {path}")
    header, rows = read(path)
    scores = {row["id"]: row["scores"][key] for row in rows if row["scores"].get(key) is not None}
    if not scores:
        raise ValueError(f"{path} has no score for {key}")
    return header, scores


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["merge", "compare"])
    ap.add_argument("paths", type=Path, nargs="+", help="merge: OUT PART...; compare: A B")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--manifests", type=Path, default=MANIFEST_DIR)
    args = ap.parse_args(argv)
    if args.command == "merge":
        merge(args.paths[0], args.paths[1:], args.manifests, args.limit)
    else:
        a, b = args.paths
        print(compare(a, b))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
