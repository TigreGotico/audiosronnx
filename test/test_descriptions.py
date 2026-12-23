"""Registry descriptions state no speed: the board holds the measured speed of each engine."""
from __future__ import annotations

import re

import pytest

from audiosronnx import ENGINE_REGISTRY

SPEED = re.compile(r"real[- ]?time|\bRTF\b|\bfast|\bslow|\bquick|speed|\d\s*[x×]", re.IGNORECASE)


@pytest.mark.parametrize("name", sorted(ENGINE_REGISTRY))
def test_description_states_no_speed(name):
    assert not SPEED.search(ENGINE_REGISTRY[name].description)


@pytest.mark.xfail(strict=True, reason="a dimension reads as a multiplier")
@pytest.mark.parametrize("text", ["3x3 conv", "a 3 × 3 kernel"])
def test_a_dimension_is_not_a_speed(text):
    assert not SPEED.search(text)


@pytest.mark.parametrize("text", ["3x faster", "12x realtime", "4×", "2.5x the throughput", "4x, on CPU"])
def test_a_multiplier_is_a_speed(text):
    assert SPEED.search(text)
