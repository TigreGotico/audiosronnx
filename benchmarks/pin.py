"""Hold a run to ``--threads`` CPU cores.

The BLAS pool of NumPy takes its size when NumPy is imported, so this runs before that
import and imports the standard library only.
"""
from __future__ import annotations

import argparse
import os

DEFAULT_THREADS = 4


def pin(argv: list[str]) -> None:
    """Set the BLAS thread variables and the CPU affinity of this process."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    threads = ap.parse_known_args(argv)[0].threads
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(threads)
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:threads])
