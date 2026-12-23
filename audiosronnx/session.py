"""The model files and ONNX Runtime sessions of one engine."""
from __future__ import annotations

import os
import threading
from typing import List, Optional

from audiosronnx import resolver


class ModelFiles:
    """Where an engine gets its model files and its sessions.

    ``num_threads`` is the intra-op thread count of each session. ``None`` gives
    ``default_threads``: the CPU count, unless the engine states another number.
    0 as ``default_threads`` leaves the count to ONNX Runtime.
    """

    def __init__(self, hf_repo: str, revision: str, providers: Optional[List[str]],
                 cache_dir: Optional[str], num_threads: Optional[int],
                 default_threads: Optional[int] = None):
        if num_threads is not None and num_threads < 1:
            raise ValueError(f"num_threads must be 1 or more, not {num_threads}")
        self.hf_repo = hf_repo
        self.revision = revision
        self.providers = providers or ["CPUExecutionProvider"]
        self.cache_dir = cache_dir
        self.num_threads = num_threads
        self.default_threads = default_threads
        #: hold it around the check and the first load of the sessions
        self.lock = threading.Lock()

    def __reduce__(self):  # a copy or a pickle of an engine gets its own lock
        return type(self), (self.hf_repo, self.revision, self.providers, self.cache_dir,
                            self.num_threads, self.default_threads)

    def path(self, name: str, explicit: Optional[str] = None) -> str:
        """``explicit`` when given, else the local path of ``name`` from the model repo."""
        return explicit or resolver.resolve(
            name, hf_repo=self.hf_repo, revision=self.revision, cache_dir=self.cache_dir)

    def options(self):
        """New ``SessionOptions`` with the thread count, for an engine to add to."""
        import onnxruntime as ort

        opts = ort.SessionOptions()
        threads = self.num_threads
        if threads is None:
            threads = self.default_threads
        opts.intra_op_num_threads = (os.cpu_count() or 4) if threads is None else threads
        return opts

    def session(self, name: str, explicit: Optional[str] = None, options=None):
        """An ``InferenceSession`` of the file that :meth:`path` gives."""
        import onnxruntime as ort

        return ort.InferenceSession(
            self.path(name, explicit), sess_options=options or self.options(),
            providers=self.providers)
