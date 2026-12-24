"""Cross-engine benchmark for audiosronnx.

This package scores every registered engine on fixed clips of pinned datasets with the
``speechonnxmetrics`` library, then renders the results into the docs. It is kept out of
the runtime package: it lives behind the ``benchmark`` install extra and is never
imported by ``audiosronnx`` itself.

:mod:`benchmarks.clips` names the clips, :mod:`benchmarks.mix` the conditions,
:mod:`benchmarks.run` scores one engine under one condition and :mod:`benchmarks.results`
holds the result files.
"""
