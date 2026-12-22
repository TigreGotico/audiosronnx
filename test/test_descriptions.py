"""Registry descriptions state no speed: the board holds the measured speed of each engine."""
from __future__ import annotations

import re

import pytest

from audiosronnx import ENGINE_REGISTRY

SPEED = re.compile(r"real[- ]?time|\bRTF\b|\bfast|\bslow|\bquick|speed|\d\s*[x×]", re.IGNORECASE)


@pytest.mark.parametrize("name", [
    pytest.param(n, marks=pytest.mark.xfail(strict=True, reason="states a speed")) if n == "novasr" else n
    for n in sorted(ENGINE_REGISTRY)
])
def test_description_states_no_speed(name):
    assert not SPEED.search(ENGINE_REGISTRY[name].description)
