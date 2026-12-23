"""The scoring step of the benchmark keeps the scores of the metrics that work."""
import sys
import types

import numpy as np
import pytest

from benchmarks import harness


@pytest.mark.xfail(strict=True, reason="one failing metric loses every score of its group")
def test_a_failing_metric_keeps_the_other_scores(monkeypatch):
    # speechonnxmetrics: score() raises on a failing metric, and score_batch() records it
    def score(audio, metrics, ref=None, sr=None):
        raise RuntimeError("boom")

    def score_batch(audios, metrics, refs=None, sr=None):
        good, bad = metrics
        return [{good: 3.0, bad: None, "_errors": {bad: "boom"}} for _ in audios]

    fake = types.ModuleType("speechonnxmetrics")
    fake.score, fake.score_batch = score, score_batch
    monkeypatch.setitem(sys.modules, "speechonnxmetrics", fake)

    plan = harness.TrackPlan(kind="denoise", primary="a", noref_metrics=["a", "b"],
                             intrusive_metrics=["c", "d"], intrusive_rate=16000,
                             speaker_guard=False)
    audio = np.zeros(1600, dtype=np.float32)
    row = harness._score_sample(plan, audio, 16000, audio, 16000)
    assert row["a"] == 3.0
    assert row["c"] == 3.0
    assert row["b"] is None and row["d"] is None
