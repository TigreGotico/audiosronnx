"""Crossfaded windows for the engines whose graph takes a fixed window."""
from __future__ import annotations

from typing import Iterator, Tuple

import numpy as np


def crossfade_windows(n: int, window: int, overlap: int) -> Iterator[Tuple[int, np.ndarray]]:
    """The start and the weights of each window over ``n`` samples or frames.

    Each window is full and the last one ends at ``n``, so no window lies inside another.
    The weights sum to one. ``n <= window`` gives one window, which starts at 0.
    """
    starts = list(range(0, n - window, window - overlap)) + [max(n - window, 0)]
    ramp = np.linspace(0.0, 1.0, overlap)
    for i, start in enumerate(starts):
        weight = np.ones(window)
        if i > 0:
            # the last window reaches back past the crossfade: it is silent up to there
            fade_in = starts[i - 1] + window - overlap - start
            weight[:fade_in] = 0.0
            weight[fade_in:fade_in + overlap] = ramp
        if start + window < n:
            weight[-overlap:] = ramp[::-1]
        yield start, weight
