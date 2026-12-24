"""Regression floor for the benchmark board, opt-in: ``pytest -m benchmark``.

It downloads weights and audio. It scores the first clips of each engine in
``benchmarks/floors.json`` again. A clip must not score below its row in the published
result file, less ``epsilon``, and the mean must not score below the floor, less
``epsilon``. A red result is a real regression: a model, the DSP or the metrics library
moved the number. A track with neither is skipped.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import pytest

pytestmark = pytest.mark.benchmark

FLOORS = json.loads((Path(__file__).resolve().parent.parent / "benchmarks" / "floors.json").read_text())


@pytest.mark.parametrize("track", FLOORS["tracks"], ids=lambda t: f"{t['engine']}-{t['condition']}")
def test_default_engine_keeps_its_scores(track, tmp_path):
    pytest.importorskip("speechonnxmetrics")
    pytest.importorskip("pyarrow")
    from benchmarks import results, run

    engine, condition, key = track["engine"], track["condition"], track["key"]
    published = results.published_floor(run.OUT_DIR, condition, engine, key)
    floor, epsilon = track["floor"], FLOORS["epsilon"]
    if published is None and floor is None:
        pytest.skip("no result is published and no floor is set")
    threads = published[0]["threads"] if published else run.DEFAULT_THREADS

    _, rows = results.read(run.run(engine, condition, tmp_path, limit=FLOORS["clips"], threads=threads))
    for row in rows:
        assert row["scores"][key] is not None, row["errors"]
        if published:
            assert row["id"] in published[1], f"the published result has no score for {row['id']}"
            assert row["scores"][key] >= published[1][row["id"]] - epsilon, row["id"]
    if floor is not None:
        assert statistics.fmean(row["scores"][key] for row in rows) >= floor - epsilon
