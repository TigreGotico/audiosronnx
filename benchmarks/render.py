"""Render the result files into the docs, between HTML comment markers.

``python -m benchmarks.render`` reads ``results/published/<condition>/<engine>.jsonl`` and the
committed manifests, and rewrites each ``<!-- benchmark:ID:start -->`` to
``<!-- benchmark:ID:end -->`` block.

A table takes whole runs of the committed manifest only, from an unchanged tree, with the
metrics version, NumPy version, scoring code and thread count of ``input``; each file that
is left out is named. A block with no result stays as it is. The same files give the same
text.
"""
from __future__ import annotations

import argparse
import re
import statistics
import subprocess
from pathlib import Path
from typing import Optional

from . import results
from .clips import MANIFEST_DIR, load_manifest, manifest_sha256
from .run import engines_for
from .score import keys

BENCH_DIR = Path(__file__).resolve().parent
PUBLISHED_DIR = BENCH_DIR / "results" / "published"
REPO = BENCH_DIR.parent

#: marker, document, conditions
SECTIONS = [
    ("benchmark:denoise", "docs/denoising.md", ("noisy", "snr0", "snr5", "snr10", "snr20", "clean")),
    ("benchmark:enhance", "docs/denoising.md", ("restore",)),
    ("benchmark:sr", "docs/engines.md", ("sr8k", "sr16k")),
    ("benchmark:separate", "docs/separation.md", ("sep0db",)),
]
#: the metric of the first table of each condition; other conditions use DNSMOS
_HEADLINE = {"sr8k": "sigmos.ovrl", "sr16k": "sigmos.ovrl", "restore": "sigmos.ovrl", "sep0db": "si_sdri"}
#: below this correlation the peak gives no delay. In a synthetic check on speech-like
#: signals, an output with the magnitudes of the reference and random phase reaches 0.29,
#: and a late copy in noise at -5 dB SNR keeps 0.47
MIN_CORRELATION = 0.4
_LABELS = {"dnsmos.ovrl": "DNSMOS OVRL", "dnsmos.sig": "DNSMOS SIG", "dnsmos.bak": "DNSMOS BAK",
           "sigmos.ovrl": "SIGMOS OVRL", "si_sdr": "SI-SDR dB", "si_sdri": "SI-SDRi dB",
           "stoi": "STOI", "estoi": "ESTOI", "lsd": "LSD ↓", "mel_l1": "mel-L1 ↓", "mcd": "MCD ↓",
           "speaker_similarity": "Speaker similarity"}


#: stored in the result files and not shown in a table
_STORED_ONLY = {"dnsmos_p808", "log_f0_rmse", *(f"sigmos.{d}" for d in ("sig", "noise", "col", "disc", "loud", "reverb"))}


def _size(bytes_) -> str:
    if not bytes_:
        return "—"
    mb = bytes_ / 1e6
    return f"{mb:.1f} MB" if mb >= 1 else f"{bytes_ / 1e3:.0f} KB"


def _mean(entry: dict) -> str:
    return f"{entry['mean']:.3f}" if "mean" in entry else "—"


def _diff(entry: dict) -> str:
    if "diff" not in entry:
        return "—"
    if "diff_low" not in entry:
        return f"{entry['diff']:+.3f}"
    return f"{entry['diff']:+.3f} [{entry['diff_low']:+.3f}, {entry['diff_high']:+.3f}]"


def _delay(rows: list[dict]) -> str:
    """The median delay of the clips where the correlation gives one, marked with ``*`` above
    1 ms. No figure when those are fewer than half of the clips."""
    measured = [row for row in rows if row["delay_ms"] is not None]
    delays = [row["delay_ms"] for row in measured if row["correlation"] >= MIN_CORRELATION]
    if not delays or 2 * len(delays) < len(measured):
        return "—"
    median = statistics.median(delays)
    return f"{median:.2f}" + (" \\*" if abs(median) > 1 else "")


def _table(header: list[str], rows: list[list]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(c).replace("|", "\\|") for c in line) + " |" for line in lines)


def _results(folder: Path, manifests: Path) -> dict:
    """``{engine: (header, rows)}`` of the runs of one condition that a table takes."""
    found = {}
    for path in sorted(folder.glob("*.jsonl")):
        name = f"{folder.name}/{path.name}"
        if re.search(r"\.part\d+of\d+$", path.stem):
            print(f"{name}: left out, a part of a split run")
            continue
        header, rows = results.read(path)
        if header is None:
            print(f"{name}: left out, no header")
            continue
        if header["engine"] != path.stem:
            raise ValueError(f"{name} holds the run of {header['engine']}")
        if header["condition"] != folder.name:
            raise ValueError(f"{name} holds a run of the condition {header['condition']}")
        if not (manifests / f"{header['set']}.json").is_file():
            print(f"{name}: left out, no manifest of {header['set']}")
        elif manifest_sha256(load_manifest(header["set"], manifests)) != header["manifest_sha256"]:
            print(f"{name}: left out, not the run of the committed manifest")
        else:
            found[path.stem] = header, rows
    if "input" not in found:
        return {}
    baseline = found["input"][0]
    for engine, (header, rows) in list(found.items()):
        reason = results.left_out(header, rows, baseline)
        if reason:
            print(f"{folder.name}/{engine}.jsonl: left out, {reason}")
            del found[engine]
    return found if "input" in found else {}


def _condition(condition: str, found: dict, folder: Path) -> str:
    """The tables of one condition. ``found`` holds ``input``, the baseline."""
    baseline = found["input"]
    summaries = {engine: results.summarize(result, baseline) for engine, result in found.items()}
    head = _HEADLINE.get(condition, "dnsmos.ovrl")
    # Every headline metric is higher-is-better. A mean without its failed clips is not the
    # mean of the others, so an engine with failed clips comes after the complete ones.
    failed_clips = {e: sum(summaries[e][head]["failed"].values()) for e in found}
    engines = sorted((e for e in found if e != "input"),
                     key=lambda e: (failed_clips[e] > 0, -summaries[e][head].get("diff", float("-inf")), e))
    # engines whose interval against the first one holds zero
    tied = set()
    few = any(summaries[e][head]["pairs"] < results.MIN_PAIRS for e in engines)
    for engine in engines[1:]:
        entry = results.summarize(found[engine], found[engines[0]])[head]
        few = few or entry["pairs"] < results.MIN_PAIRS
        if "diff_low" in entry and entry["diff_low"] <= 0 <= entry["diff_high"]:
            tied.add(engine)

    main = []
    for engine in ["input", *engines]:
        header, rows = found[engine]
        entry = summaries[engine][head]
        failed = failed_clips[engine]
        if engine == "input":
            main.append(["input (untouched)", "—", _mean(entry), "—", entry["n"], failed, *["—"] * 8])
            continue
        speed = results.speed(rows)
        main.append([engine + (" †" if engine in tied else ""), _diff(entry), _mean(entry), entry["pairs"], entry["n"], failed, _delay(rows),
                     "—" if speed["rtf"] is None else f"{speed['rtf']:.3f}", speed["cpu"], header["threads"],
                     f"{speed['load_s']:.2f}", f"{speed['peak_mb']:.0f}", _size(header["model_bytes"]),
                     header["license"]])

    hidden = _STORED_ONLY | ({"stoi"} if condition == "restore" else set())
    others = [k for k in keys(condition) if k != head and k not in hidden]
    more = []
    for engine in ["input", *engines]:
        cells = [summaries[engine][k] for k in others]
        more.append([engine, *(_mean(c) if engine == "input" or "diff" not in c
                               else f"{_mean(c)} ({_diff(c)})" for c in cells)])

    failures = [f"- {engine}, {_LABELS.get(key, key)}, {count} of {len(found[engine][1])} clips: "
                + " ".join(reason.split())
                for engine in ["input", *engines] for key, entry in summaries[engine].items()
                for reason, count in sorted(entry["failed"].items())]

    headers = [found[e][0] for e in ["input", *engines]]
    versions = sorted({", ".join(f"{name} {v}" for name, v in sorted(h["versions"].items())) for h in headers})
    commits = sorted({h["commit"][:10] for h in headers})
    first = headers[0]
    parts = [
        f"### `{condition}`",
        f"Dataset `{first['dataset']}`, revision `{first['revision'][:10]}`, seed {first['seed']}. "
        f"Versions: {'; '.join(versions)}. Commit: {', '.join(f'`{c}`' for c in commits)}.",
        _table(["Engine", f"{_LABELS[head]}: difference to input [95 %]", "Mean", "Pairs", "Scored",
                "Failed", "Delay ms", "Median RTF", "CPU", "Threads", "Load s", "Peak MB", "Model size", "Licence"], main),
        "Other metrics: the mean, then the difference to the input.",
        _table(["Engine", *(_LABELS[k] for k in others)], more),
    ]
    notes = []
    if any(row[6].endswith("*") for row in main):
        notes.append(f"\\* The median delay is above 1 ms, in clips where the output follows the reference "
                     f"(correlation {MIN_CORRELATION} or more). The metrics against the reference see it.")
    if any(failed_clips.values()):
        notes.append("Engines with failed clips come after the complete ones: their scores leave those clips out.")
    if few:
        notes.append(f"Fewer than {results.MIN_PAIRS} pairs: no interval, so the order can be chance.")
    parts[3:3] = notes
    if tied:
        notes_tied = (f"† No difference from `{engines[0]}`, the first engine, is shown: the 95 % interval of "
                      "the paired difference holds zero.")
        parts.insert(3, notes_tied)
    missing = [e for e in engines_for(condition) if e not in found]
    if missing:
        parts.append(f"No result for this condition: {', '.join(f'`{e}`' for e in missing)}.")
    broken = [f"- `{e}` does not load: {(folder / f'{e}.error').read_text(encoding='utf-8').strip()}"
              for e in missing if (folder / f"{e}.error").is_file()]
    if broken:
        parts.append("\n".join(broken))
    if failures:
        parts.append("Failed scores:\n\n" + "\n".join(failures))
    return "\n\n".join(parts)


def _replace_block(text: str, marker: str, content: str) -> str:
    start = f"<!-- {marker}:start -->"
    end = f"<!-- {marker}:end -->"
    block = f"{start}\n\n{content}\n\n{end}"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.DOTALL)
    if not pattern.search(text):
        raise KeyError(f"marker {marker!r} not found in target document")
    return pattern.sub(lambda _: block, text)


def _check_committed(manifests: Path) -> None:
    """Refuse when a manifest of this tree differs from its commit."""
    if not manifests.is_dir() or not manifests.resolve().is_relative_to(BENCH_DIR.parent.resolve()):
        return
    changed = subprocess.check_output(["git", "-C", str(manifests), "status", "--porcelain", "--", "."], text=True)
    if changed:
        raise SystemExit(f"{manifests} holds manifests that are not committed:\n{changed}")


def render_all(published: Path = PUBLISHED_DIR, repo: Path = REPO, manifests: Path = MANIFEST_DIR) -> list[Path]:
    """Write every block that has results. Gives the files that changed."""
    _check_committed(manifests)
    changed: list[Path] = []
    for marker, document, conditions in SECTIONS:
        tables = []
        for condition in conditions:
            found = _results(published / condition, manifests)
            if len(found) > 1:
                tables.append(_condition(condition, found, published / condition))
            else:
                print(f"{marker}: no {'engine results' if found else 'input.jsonl'} for {condition}")
        if not tables:
            print(f"{marker}: table in {document} left as it is")
            continue
        path = repo / document
        text = path.read_text(encoding="utf-8")
        new = _replace_block(text, marker, "\n\n".join(tables))
        if new != text:
            path.write_text(new, encoding="utf-8")
            changed.append(path)
    return changed


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=PUBLISHED_DIR)
    ap.add_argument("--repo", type=Path, default=REPO, help="the tree whose docs get the tables")
    ap.add_argument("--manifests", type=Path, default=MANIFEST_DIR)
    args = ap.parse_args(argv)
    for path in render_all(args.results, args.repo, args.manifests):
        print(f"updated {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
