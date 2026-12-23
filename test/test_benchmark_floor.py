"""Regression floor for the benchmark board, opt-in: ``pytest -m benchmark``.

It downloads weights and audio. It scores the first clips of each default engine again and
fails when one scores below its row in the published result file, less ``EPSILON``. A red
result is a real regression: a model, the DSP or the metrics library moved the number.
"""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.benchmark

EPSILON = 0.05
CLIPS = 4


@pytest.mark.parametrize("engine, condition, key", [
    ("dpdfnet", "noisy", "dnsmos.ovrl"),
    ("lavasr", "sr8k", "sigmos.ovrl"),
    ("voicefixer", "restore", "dnsmos.ovrl"),
])
def test_default_engine_meets_its_published_scores(engine, condition, key, tmp_path):
    pytest.importorskip("speechonnxmetrics")
    pytest.importorskip("pyarrow")
    from benchmarks import results, run

    published = run.OUT_DIR / condition / f"{engine}.jsonl"
    if not published.is_file():
        pytest.skip(f"no published result: {published}")
    header, rows = results.read(published)
    floor = {row["id"]: row["scores"][key] for row in rows}

    _, again = results.read(run.run(engine, condition, tmp_path, limit=CLIPS, threads=header["threads"]))
    for row in again:
        assert row["scores"][key] >= floor[row["id"]] - EPSILON, row["id"]
