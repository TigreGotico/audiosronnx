"""Render the result files into the docs, between HTML comment markers.

``python -m benchmarks.render`` reads ``results/published/<condition>/<engine>.jsonl`` and
rewrites each ``<!-- benchmark:ID:start -->`` to ``<!-- benchmark:ID:end -->`` block. A table
takes whole runs only, with the manifest, metrics version and thread count of ``input``; each
file that is left out is named. A block with no result stays as it is. The same files give the
same text.
"""
from __future__ import annotations

import re
import statistics
from pathlib import Path

from . import results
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
_LABELS = {"dnsmos.ovrl": "DNSMOS OVRL", "dnsmos.sig": "DNSMOS SIG", "dnsmos.bak": "DNSMOS BAK",
           "sigmos.ovrl": "SIGMOS OVRL", "si_sdr": "SI-SDR dB", "si_sdri": "SI-SDRi dB",
           "stoi": "STOI", "estoi": "ESTOI", "lsd": "LSD ↓", "mel_l1": "mel-L1 ↓", "mcd": "MCD ↓",
           "speaker_similarity": "Speaker similarity"}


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
    """The median delay, marked with ``*`` above 1 ms."""
    delays = [row["delay_ms"] for row in rows if row["delay_ms"] is not None]
    if not delays:
        return "—"
    median = statistics.median(delays)
    return f"{median:.2f}" + (" \\*" if abs(median) > 1 else "")


def _table(header: list[str], rows: list[list]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(c).replace("|", "\\|") for c in line) + " |" for line in lines)


def _left_out(header: dict, rows: list[dict], baseline: dict) -> str:
    """Why a run cannot stand in the table of ``baseline``; empty when it can."""
    if len({row["id"] for row in rows}) != header["clips"]:
        return f"{len(rows)} of {header['clips']} clips"
    if header["manifest_sha256"] != baseline["manifest_sha256"]:
        return "another manifest than input"
    if header["versions"]["speechonnxmetrics"] != baseline["versions"]["speechonnxmetrics"]:
        return "another speechonnxmetrics version than input"
    if header["threads"] != baseline["threads"]:
        return "another thread count than input"
    return ""


def _results(folder: Path) -> dict:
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
        found[path.stem] = header, rows
    if "input" not in found:
        return {}
    baseline = found["input"][0]
    for engine, (header, rows) in list(found.items()):
        reason = _left_out(header, rows, baseline)
        if reason:
            print(f"{folder.name}/{engine}.jsonl: left out, {reason}")
            del found[engine]
    return found if "input" in found else {}


def _condition(condition: str, found: dict) -> str:
    """The tables of one condition. ``found`` holds ``input``, the baseline."""
    baseline = found["input"]
    summaries = {engine: results.summarize(result, baseline) for engine, result in found.items()}
    head = _HEADLINE.get(condition, "dnsmos.ovrl")
    # every headline metric is higher-is-better; an engine with no difference comes last
    engines = sorted((e for e in found if e != "input"),
                     key=lambda e: (-summaries[e][head].get("diff", float("-inf")), e))

    main = []
    for engine in ["input", *engines]:
        header, rows = found[engine]
        entry = summaries[engine][head]
        failed = sum(entry["failed"].values())
        if engine == "input":
            main.append(["input (untouched)", "—", _mean(entry), "—", entry["n"], failed, *["—"] * 8])
            continue
        speed = results.speed(rows)
        main.append([engine, _diff(entry), _mean(entry), entry["pairs"], entry["n"], failed, _delay(rows),
                     "—" if speed["rtf"] is None else f"{speed['rtf']:.3f}", speed["cpu"], header["threads"],
                     f"{speed['load_s']:.2f}", f"{speed['peak_mb']:.0f}", _size(header["model_bytes"]),
                     header["license"]])

    others = [k for k in keys(condition) if k != head]
    more = []
    for engine in ["input", *engines]:
        cells = [summaries[engine][k] for k in others]
        more.append([engine, *(_mean(c) if engine == "input" or "diff" not in c
                               else f"{_mean(c)} ({_diff(c)})" for c in cells)])

    failures = [f"- {engine}, {_LABELS[key]}, {count} of {len(found[engine][1])} clips: "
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
    if any(row[6].endswith("*") for row in main):
        parts.insert(3, "\\* The median delay is above 1 ms. The metrics against the reference see the late output.")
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


def render_all(published: Path = PUBLISHED_DIR, repo: Path = REPO) -> list[Path]:
    """Write every block that has results. Gives the files that changed."""
    changed: list[Path] = []
    for marker, document, conditions in SECTIONS:
        tables = []
        for condition in conditions:
            found = _results(published / condition)
            if len(found) > 1:
                tables.append(_condition(condition, found))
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


def main() -> int:
    for path in render_all():
        print(f"updated {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
